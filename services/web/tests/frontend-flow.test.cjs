const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");
const N = require("../frontend/viewer.js");
const html = readFileSync(join(__dirname, "../frontend/index.html"), "utf8");
const script = readFileSync(join(__dirname, "../frontend/app.js"), "utf8");
const tick = () => new Promise(setImmediate);

test("number markers select the same card, hover highlights, show-all clears selection", async () => {
  const ui = page();
  await ui.select(image("two.png"));
  const regions = [
    { x: 1, y: 1, width: 3, height: 3, pixels: 9 },
    { x: 12, y: 5, width: 4, height: 3, pixels: 12 },
  ];
  ui.requests[0].respond({ ...result("raw"), regions });
  await tick();
  const markers = ui.get("region-markers").children,
    cards = ui.get("regions").children;
  assert.equal(markers.length, 2);
  assert.equal(markers[1].textContent, "2");
  cards[1].emit("mouseenter");
  assert.equal(ui.get("region-highlight").hidden, false);
  markers[1].click();
  assert.deepEqual(ui.viewer.focused, regions[1]);
  assert.equal(cards[1]["aria-pressed"], "true");
  assert.equal(markers[1]["aria-pressed"], "true");
  ui.get("focus-findings").click();
  assert.equal(cards[1]["aria-pressed"], "false");
  assert.equal(ui.get("region-highlight").hidden, true);
});
test("hold comparison restores mask on release, cancel, focus loss and keyboard", async () => {
  const ui = page();
  await ui.select(image("x.png"));
  ui.requests[0].respond(result("raw"));
  await tick();
  const button = ui.get("hold-original"),
    camera = { ...ui.viewer.camera };
  for (const event of [
    "pointerup",
    "pointercancel",
    "lostpointercapture",
    "blur",
  ]) {
    button.emit("pointerdown", {
      button: 0,
      pointerId: 1,
      preventDefault() {},
    });
    assert.equal(ui.viewer.comparing, true);
    assert.equal(ui.get("region-markers").hidden, true);
    button.emit(event);
    assert.equal(ui.viewer.comparing, false);
  }
  button.emit("keydown", { key: " ", preventDefault() {} });
  assert.equal(ui.viewer.comparing, true);
  button.emit("keyup", { key: " ", preventDefault() {} });
  assert.equal(ui.viewer.comparing, false);
  button.emit("pointerdown", { button: 0, pointerId: 1, preventDefault() {} });
  ui.window.emit("blur");
  assert.equal(ui.viewer.comparing, false);
  assert.deepEqual(ui.viewer.camera, camera);
  assert.equal(ui.get("download-mask").href, "data:image/png;base64,raw");
});
test("copy summary and accessible clipboard-denied fallback", async () => {
  const ui = page();
  await ui.select(image("x.png"));
  ui.requests[0].respond(result("raw"));
  await tick();
  ui.get("copy-result").click();
  await tick();
  assert.ok(ui.copied[0].startsWith("Non Slop:"));
  assert.equal(ui.get("copy-status").textContent, "Скопировано");
  ui.clipboard.writeText = async () => {
    throw new Error("denied");
  };
  ui.get("copy-result").click();
  await tick();
  assert.equal(ui.get("copy-fallback").hidden, false);
  assert.equal(ui.get("copy-fallback").selected, true);
  assert.equal(ui.get("copy-fallback").value, ui.copied[0]);
  ui.get("clear-file").click();
  assert.equal(ui.get("copy-fallback").hidden, true);
});
test("marker positions follow native pan/zoom and avoid a coincident neighbour", () => {
  const regions = [
    { x: 100, y: 100, width: 20, height: 20 },
    { x: 100, y: 100, width: 20, height: 20 },
  ];
  const c = {
    x: 10,
    y: 20,
    scale: 2,
    width: 800,
    height: 600,
    iw: 1000,
    ih: 1000,
  };
  const points = N.markerLayout(regions, c);
  assert.equal(points[0].anchorX, 230);
  assert.equal(points[0].anchorY, 240);
  assert.ok(
    Math.hypot(points[1].x - points[0].x, points[1].y - points[0].y) >= 28,
  );
  assert.equal(N.markerLayout(regions, { ...c, x: -1000 })[0].visible, false);
});

test("all three demo buttons point to bundled JPEGs", () => {
  const examples = [...html.matchAll(/data-example="([^"]+)"/g)].map(
    (match) => match[1],
  );
  assert.deepEqual(examples, ["clean.jpg", "edited.jpg", "multiple.jpg"]);
  for (const name of examples) {
    const bytes = readFileSync(join(__dirname, "../frontend/examples", name));
    assert.equal(bytes[0], 255);
    assert.equal(bytes[1], 216);
  }
});
test("server explanation is visible, safe as text, and cleared with file", async () => {
  const ui = page();
  await ui.select(image("explain.png"));
  const text = "Модель выделила одну область <img onerror=bad()>.";
  const region = { x: 2, y: 1, width: 8, height: 6, pixels: 30 };
  ui.requests[0].respond({
    ...result("x"),
    regions: [region],
    explanation: {
      version: 1,
      summary: text,
      caveat: "Описание маски.",
      location_method: "Сетка 3x3.",
      regions: [
        {
          index: 0,
          location: "вверху слева",
          text: "Область 1: вверху слева.",
        },
      ],
    },
  });
  await tick();
  assert.equal(ui.get("explanation-panel").hidden, false);
  assert.equal(ui.get("explanation-summary").textContent, text);
  assert.equal(
    ui.get("regions").children[0]["aria-label"],
    "Область 1: вверху слева. Приблизить область.",
  );
  ui.get("clear-file").click();
  assert.equal(ui.get("explanation-panel").hidden, true);
  assert.equal(ui.get("explanation-summary").textContent, "");
});
test("older worker without explanation is still usable", async () => {
  const ui = page();
  await ui.select(image("old.png"));
  ui.requests[0].respond(result("x"));
  await tick();
  assert.equal(ui.get("results").hidden, false);
  assert.equal(ui.get("explanation-panel").hidden, true);
});

test("Telegram link uses one public config request and does not refetch during uploads", async () => {
  const ui = page();
  assert.equal(ui.configRequests.length, 1);
  assert.equal(ui.get("telegram-bot").hidden, true);
  assert.equal(ui.get("telegram-bot").href, undefined);
  ui.configRequests[0].respond({ telegram_url: "https://t.me/NonSlopBot" });
  await tick();
  assert.equal(ui.get("telegram-bot").hidden, false);
  assert.equal(ui.get("telegram-bot").href, "https://t.me/NonSlopBot");
  await ui.select(image("first.png"));
  ui.get("clear-file").click();
  await ui.select(image("second.png"));
  assert.equal(ui.configRequests.length, 1);
});
for (const telegram_url of [
  null,
  "",
  "javascript:alert(1)",
  "https://t.me.evil.test/NonSlopBot",
  "https://t.me/NonSlopBot?start=x",
  "https://t.me/NonSlopBot\n",
]) {
  test(
    "Telegram link stays hidden for invalid config: " +
      JSON.stringify(telegram_url),
    async () => {
      const ui = page();
      ui.configRequests[0].respond({ telegram_url });
      await tick();
      assert.equal(ui.get("telegram-bot").hidden, true);
      assert.equal(ui.get("telegram-bot").href, undefined);
    },
  );
}
for (const failure of ["network", "http", "json"]) {
  test("config failure leaves upload usable: " + failure, async () => {
    const ui = page();
    if (failure === "network")
      ui.configRequests[0].reject(new Error("offline"));
    else if (failure === "json") ui.configRequests[0].respondInvalidJSON();
    else ui.configRequests[0].respond({}, false, 503);
    await tick();
    assert.equal(ui.get("telegram-bot").hidden, true);
    await ui.select(image("sample.png"));
    assert.equal(ui.requests[0].url, "/api/analyze");
  });
}
test("about dialog closes without delay when animations are disabled", async () => {
  const ui = page();
  assert.match(html, /<dialog[^>]+aria-labelledby="about-title"/);
  assert.equal(ui.get("about-dialog").open, false);
  ui.get("about-project").click();
  assert.equal(ui.get("about-dialog").open, true);
  ui.get("close-about").click();
  await tick();
  assert.equal(ui.get("about-dialog").open, false);
});
for (const method of ["cross", "Escape"]) {
  test(
    "about dialog reverses both animations before closing: " + method,
    async () => {
      const ui = page(),
        dialog = ui.get("about-dialog");
      const finishes = [],
        reversals = [0, 0];
      const animations = reversals.map((_, i) => ({
        reverse() {
          reversals[i]++;
        },
        finished: new Promise((resolve) => finishes.push(resolve)),
      }));
      dialog.getAnimations = (options) => {
        assert.equal(options.subtree, true);
        return animations;
      };
      let prevented = 0;
      const close = () =>
        method === "cross"
          ? ui.get("close-about").click()
          : dialog.emit("cancel", {
              preventDefault() {
                prevented++;
              },
            });
      ui.get("about-project").click();
      close();
      close();
      assert.deepEqual(reversals, [1, 1]);
      assert.equal(prevented, method === "Escape" ? 2 : 0);
      assert.equal(dialog.open, true);
      finishes[0]();
      await tick();
      assert.equal(dialog.open, true);
      finishes[1]();
      await tick();
      assert.equal(dialog.open, false);
      ui.get("about-project").click();
      dialog.getAnimations = () => [];
      close();
      await tick();
      assert.equal(dialog.open, false);
    },
  );
}
test("cancelling an animation does not leave the about dialog stuck open", async () => {
  const ui = page(),
    dialog = ui.get("about-dialog");
  let cancel;
  dialog.getAnimations = () => [
    {
      reverse() {},
      finished: new Promise((resolve, reject) => {
        cancel = reject;
      }),
    },
  ];
  ui.get("about-project").click();
  ui.get("close-about").click();
  cancel(new Error("Animation cancelled"));
  await tick();
  assert.equal(dialog.open, false);
});

test("queued job reports pending/running and renders final mask", async () => {
  const ui = page();
  await ui.select(image("queued.png"));
  assert.equal(ui.get("result-placeholder").hidden, false);
  assert.equal(ui.get("results").hidden, true);
  ui.requests[0].respond({ job_id: "a".repeat(32) }, true, 202);
  await tick();
  assert.equal(ui.requests[1].url, "/api/jobs/" + "a".repeat(32));
  ui.requests[1].respond({ status: "pending", queue_position: 2 });
  await tick();
  assert.match(ui.get("analyzing-label").textContent, /2/);
  [...ui.timers.values()].at(-1)();
  await tick();
  ui.requests[2].respond({ status: "running" });
  await tick();
  assert.equal(ui.get("analyzing-label").textContent, "Проверяем фотографию");
  [...ui.timers.values()].at(-1)();
  await tick();
  ui.requests[3].respond({ status: "done", result: result("queued-mask") });
  await tick();
  assert.equal(ui.get("result-placeholder").hidden, true);
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(
    ui.get("download-mask").href,
    "data:image/png;base64,queued-mask",
  );
});
for (const job of [
  { status: "error", error: "Queue failed" },
  { status: "unknown" },
  { status: "done" },
]) {
  test(
    "invalid/failed queued result is not rendered: " + job.status,
    async () => {
      const ui = page();
      await ui.select(image("x.png"));
      ui.requests[0].respond({ job_id: "b".repeat(32) }, true, 202);
      await tick();
      ui.requests[1].respond(job);
      await tick();
      assert.equal(ui.get("results").hidden, true);
      assert.equal(ui.get("result-placeholder").hidden, true);
      assert.equal(ui.get("retry").hidden, false);
    },
  );
}
test("clear while polling prevents stale result from appearing", async () => {
  const ui = page();
  await ui.select(image("x.png"));
  ui.requests[0].respond({ job_id: "c".repeat(32) }, true, 202);
  await tick();
  ui.get("clear-file").click();
  assert.equal(ui.requests[1].signal.aborted, true);
  ui.requests[1].respond({ status: "done", result: result("stale") });
  await tick();
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("download-mask").href, undefined);
});
test("malformed job id is rejected before polling", async () => {
  const ui = page();
  await ui.select(image("x.png"));
  ui.requests[0].respond({ job_id: "../bad" }, true, 202);
  await tick();
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.get("retry").hidden, false);
});
const image = (name) => new File(["image"], name, { type: "image/png" });
const result = (name) => ({
  manipulated: true,
  area_fraction: 0.5,
  inference_ms: 10,
  mask_base64: name,
  width: 20,
  height: 10,
  region_count: 1,
  findings_bounds: { x: 2, y: 1, width: 8, height: 6 },
});
function element(tag = "") {
  const listeners = {},
    classes = new Set();
  return {
    hidden: /\bhidden\b/.test(tag),
    checked: /\bchecked\b/.test(tag),
    disabled: false,
    open: false,
    dataset: {},
    style: {},
    textContent: "",
    children: [],
    classList: {
      add: (...ns) => ns.forEach((n) => classes.add(n)),
      remove: (...ns) => ns.forEach((n) => classes.delete(n)),
      toggle: (n, b) => (b ? classes.add(n) : classes.delete(n)),
    },
    addEventListener(t, cb) {
      (listeners[t] ??= []).push(cb);
    },
    emit(t, e = {}) {
      for (const cb of listeners[t] ?? []) cb(e);
    },
    click() {
      if (!this.disabled) this.emit("click");
    },
    showModal() {
      this.open = true;
    },
    close() {
      this.open = false;
    },
    getAnimations() {
      return [];
    },
    contains(t) {
      return t === this;
    },
    setAttribute(k, v) {
      this[k] = v;
    },
    removeAttribute(k) {
      delete this[k];
    },
    append(...items) {
      this.children.push(...items);
    },
    replaceChildren(...items) {
      this.children = items;
    },
    querySelectorAll() {
      return this.children;
    },
    focus() {
      this.focused = true;
    },
    select() {
      this.selected = true;
    },
  };
}
function page(corrupt = false, size = { width: 20, height: 10 }) {
  const nodes = new Map(
    [...html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)].map(([tag, id]) => [
      id,
      element(tag),
    ]),
  );
  const views = ["original", "overlay", "mask"].map((view) =>
    Object.assign(element(), { dataset: { view } }),
  );
  const requests = [],
    configRequests = [],
    revoked = [],
    timers = new Map();
  const copied = [];
  const clipboard = {
    writeText: async (text) => {
      copied.push(text);
    },
  };
  let timerId = 0,
    viewer;
  class MockViewer {
    constructor() {
      viewer = this;
      this.showROI = true;
      this.camera = {
        x: 0,
        y: 0,
        scale: 1,
        width: 800,
        height: 600,
        iw: size.width,
        ih: size.height,
      };
    }
    setImage(i) {
      this.image = i;
    }
    setMask(m, r) {
      this.mask = m;
      this.roi = r;
    }
    clear() {
      this.image = this.mask = null;
    }
    draw() {}
    fit() {}
    zoom() {}
    focus(b) {
      this.focused = b;
    }
    tint() {}
  }
  const get = (id) => nodes.get(id),
    window = Object.assign(element(), {
      NonSlop: { ...N, Viewer: MockViewer },
    });
  runInNewContext(script, {
    document: {
      getElementById: get,
      querySelectorAll: (s) => (s === "[data-view]" ? views : []),
      createElement: () => element(),
    },
    window,
    navigator: { clipboard },
    AbortController,
    FormData,
    File,
    Blob,
    setTimeout(cb) {
      timers.set(++timerId, cb);
      return timerId;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    URL: {
      createObjectURL: (f) => "blob:" + f.name,
      revokeObjectURL: (u) => revoked.push(u),
    },
    Image: class {
      naturalWidth = size.width;
      naturalHeight = size.height;
      decode() {
        return corrupt
          ? Promise.reject(new Error("corrupt"))
          : Promise.resolve();
      }
    },
    fetch: (url, options) =>
      new Promise((resolve, reject) =>
        (url === "/api/config" ? configRequests : requests).push({
          url,
          ...options,
          respond: (data, ok = true, status = 200) =>
            resolve({ ok, status, json: async () => data }),
          respondInvalidJSON: () =>
            resolve({
              ok: true,
              json: async () => {
                throw new Error("invalid JSON");
              },
            }),
          reject,
        }),
      ),
  });
  return {
    get,
    window,
    clipboard,
    copied,
    requests,
    configRequests,
    revoked,
    timers,
    viewer,
    views,
    async select(f, drop = false) {
      if (drop)
        get("dropzone").emit("drop", {
          preventDefault() {},
          dataTransfer: { files: [f] },
        });
      else {
        get("file-input").files = [f];
        get("file-input").emit("change");
      }
      await tick();
    },
  };
}
for (const drop of [false, true])
  test("input starts one real request: drop=" + drop, async () => {
    const ui = page(),
      f = image("sample.png");
    await ui.select(f, drop);
    assert.equal(ui.requests.length, 1);
    assert.equal(ui.requests[0].url, "/api/analyze");
    assert.equal(ui.requests[0].body.get("file"), f);
    assert.equal(ui.get("analyzing-state").hidden, false);
    ui.get("clear-file").click();
  });
test("cancel and stale response cannot overwrite the next file", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  ui.get("clear-file").click();
  assert.equal(ui.requests[0].signal.aborted, true);
  assert.equal(ui.get("loaded-workspace").hidden, true);
  await ui.select(image("second.png"));
  ui.requests[0].respond(result("old"));
  await tick();
  assert.equal(ui.get("results").hidden, true);
  ui.requests[1].respond(result("new"));
  await tick();
  assert.equal(ui.get("results").hidden, false);
  assert.equal(ui.get("download-mask").href, "data:image/png;base64,new");
  assert.equal(ui.get("download-mask").download, "second-nonslop-mask.png");
  ui.get("clear-file").click();
  assert.equal(ui.get("download-mask").href, undefined);
  assert.deepEqual(ui.revoked, ["blob:first.png", "blob:second.png"]);
});
test("corrupt file does not trigger inference", async () => {
  const ui = page(true);
  await ui.select(image("bad.png"));
  assert.equal(ui.requests.length, 0);
  assert.equal(ui.get("error-message").hidden, false);
  assert.equal(ui.get("file-input").disabled, false);
});
for (const size of [
  { width: 3672, height: 4896 },
  { width: 6000, height: 4000 },
])
  test(
    "full resolution upload and result are accepted: " +
      size.width +
      "x" +
      size.height,
    async () => {
      const ui = page(false, size);
      await ui.select(image("photo.png"));
      assert.equal(ui.requests.length, 1);
      ui.requests[0].respond({ ...result("native-mask"), ...size });
      await tick();
      assert.equal(ui.get("results").hidden, false);
      assert.equal(
        ui.get("dimensions").textContent,
        size.width + " × " + size.height + " px",
      );
      assert.equal(
        ui.get("download-mask").href,
        "data:image/png;base64,native-mask",
      );
    },
  );
test("images above 24 megapixels are rejected before upload", async () => {
  const ui = page(false, { width: 6001, height: 4000 });
  await ui.select(image("oversized.png"));
  assert.equal(ui.requests.length, 0);
  assert.match(ui.get("error-message").textContent, /24 мегапикселей/);
  assert.equal(ui.get("file-input").disabled, false);
});
test("error releases controls and retry submits same file", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  ui.requests[0].respond({ detail: "Busy" }, false);
  await tick();
  assert.equal(ui.get("retry").hidden, false);
  assert.equal(ui.get("error-message").textContent, "Busy");
  assert.equal(ui.get("result-placeholder").hidden, true);
  ui.get("retry").click();
  assert.equal(ui.requests.length, 2);
  assert.equal(ui.get("result-placeholder").hidden, false);
  ui.get("clear-file").click();
});
for (const size of [{ width: -1 }, { width: 6001, height: 4000 }])
  test("invalid dimensions never reveal downloads: " + size.width, async () => {
    const ui = page();
    await ui.select(image("a.png"));
    ui.requests[0].respond({ ...result("x"), ...size });
    await tick();
    assert.equal(ui.get("results").hidden, true);
    assert.equal(ui.get("download-mask").href, undefined);
  });
test("busy upload ignores another input", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  await ui.select(image("b.png"));
  assert.equal(ui.requests.length, 1);
  ui.get("clear-file").click();
});
test("ROI and view toggles keep legend slots and the raw mask download", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  const r = result("raw");
  ui.requests[0].respond({ ...r, roi: r.findings_bounds });
  await tick();
  const href = ui.get("download-mask").href;
  const toggle = ui.get("roi-legend");
  assert.equal(ui.get("show-roi"), undefined);
  assert.equal(ui.viewer.showROI, true);
  assert.equal(toggle["aria-pressed"], "true");
  assert.equal(toggle.disabled, false);
  assert.equal(ui.get("viewer-legend").hidden, false);
  assert.equal(ui.get("mask-legend").style.visibility, "visible");
  assert.equal(ui.get("roi-legend").style.visibility, "visible");
  for (const visible of [false, true]) {
    toggle.click();
    assert.equal(ui.viewer.showROI, visible);
    assert.equal(toggle["aria-pressed"], String(visible));
    assert.equal(toggle.style.visibility, "visible");
    assert.equal(ui.get("mask-legend").style.visibility, "visible");
    assert.equal(ui.get("viewer-legend").hidden, false);
    assert.equal(ui.get("download-mask").href, href);
  }
  assert.equal(ui.get("focus-roi"), undefined);
  assert.equal(ui.get("technical-info"), undefined);
  ui.views[0].click();
  assert.equal(ui.get("viewer-legend").hidden, false);
  assert.equal(ui.get("mask-legend").style.visibility, "hidden");
  assert.equal(ui.get("roi-legend").style.visibility, "visible");
  for (const visible of [false, true]) {
    toggle.click();
    assert.equal(ui.viewer.showROI, visible);
    assert.equal(toggle["aria-pressed"], String(visible));
    assert.equal(toggle.style.visibility, "visible");
    assert.equal(ui.get("viewer-legend").hidden, false);
    assert.equal(ui.get("mask-legend").style.visibility, "hidden");
  }
  toggle.click();
  ui.views[2].click();
  assert.equal(toggle.disabled, true);
  toggle.click();
  assert.equal(ui.viewer.showROI, false);
  assert.equal(ui.get("viewer-legend").hidden, false);
  assert.equal(ui.get("roi-legend").style.visibility, "hidden");
  assert.equal(ui.get("mask-legend").style.visibility, "hidden");
  assert.equal(ui.get("roi-legend").hidden, false);
  assert.equal(ui.get("mask-legend").hidden, false);
  ui.get("focus-findings").click();
  assert.equal(toggle.disabled, false);
  assert.equal(toggle["aria-pressed"], "false");
  assert.equal(ui.viewer.showROI, false);
  assert.equal(ui.viewer.view, "overlay");
  assert.equal(ui.get("viewer-legend").hidden, false);
  assert.equal(ui.get("mask-legend").style.visibility, "visible");
  assert.equal(ui.get("roi-legend").style.visibility, "visible");
  toggle.click();
  assert.equal(toggle["aria-pressed"], "true");
  assert.equal(ui.viewer.showROI, true);
  assert.deepEqual(ui.viewer.focused, r.findings_bounds);
  assert.equal(ui.get("download-mask").href, href);
});
test("ROI frame control is disabled when the result has no ROI", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  ui.requests[0].respond(result("raw"));
  await tick();
  assert.equal(ui.get("roi-legend").disabled, true);
  assert.equal(ui.get("roi-legend").style.visibility, "hidden");
  assert.equal(ui.get("mask-legend").style.visibility, "visible");
  assert.equal(ui.get("viewer-legend").hidden, false);
  ui.views[0].click();
  assert.equal(ui.get("roi-legend").style.visibility, "hidden");
  assert.equal(ui.get("mask-legend").style.visibility, "hidden");
  assert.equal(ui.get("viewer-legend").hidden, false);
  ui.views[2].click();
  assert.equal(ui.get("roi-legend").style.visibility, "hidden");
  assert.equal(ui.get("mask-legend").style.visibility, "hidden");
  assert.equal(ui.get("viewer-legend").hidden, false);
  assert.equal(ui.get("download-mask").href, "data:image/png;base64,raw");
});
test("non-ai leaves the AI verdict and only makes the source uncertain", () => {
  const s = N.summary({
    area_fraction: 0.1,
    manipulated: false,
    edit_source: { label: "non-ai" },
  });
  assert.equal(s.positive, true);
  assert.equal(s.disagreement, true);
  assert.equal(s.title, "Вероятная ИИ-генерация");
  assert.equal(s.attribution, "Нет уверенности в источнике генерации");
  assert.match(s.note, /источник генерации/);
  assert.doesNotMatch(s.note, /не подтверждено|сегментатор|классификатор|ROI/i);
});
test("empty classifier view is unavailable, not authentic", () => {
  const s = N.summary({
    area_fraction: 0.1,
    edit_source: { label: "non-ai", empty_view: true },
  });
  assert.equal(s.title, "Вероятная ИИ-генерация");
  assert.equal(s.attribution, "Источник генерации недоступен");
  assert.match(s.note, /Не удалось получить оценку источника генерации/);
  assert.equal(s.probabilities, null);
});
test("area below one percent is authentic and has no source attribution", () => {
  for (const source of [
    null,
    { label: "non-ai", empty_view: true },
    {
      label: "ps",
      probabilities: { ps: 1, flux1dev: 0, flux1filldev: 0, "non-ai": 0 },
    },
  ]) {
    for (const area_fraction of [0, 0.009999]) {
      const s = N.summary({
        area_fraction,
        manipulated: true,
        edit_source: source,
      });
      assert.equal(s.title, "Вероятно, настоящее изображение");
      assert.equal(s.positive, false);
      assert.equal(s.attribution, "Источник генерации не определяется");
      assert.equal(s.note, "");
      assert.equal(s.probabilities, null);
      assert.equal(s.disagreement, false);
    }
  }
});
test("AI sources use the model prediction from exactly one percent", () => {
  for (const area_fraction of [0.01, 0.010001])
    for (const label of ["ps", "flux1dev", "flux1filldev"]) {
      const probabilities = Object.fromEntries(
        N.classes.map((c) => [c, c === label ? 0.7 : 0.1]),
      );
      const s = N.summary({
        area_fraction,
        manipulated: false,
        edit_source: { label, probabilities },
      });
      assert.equal(s.positive, true);
      assert.equal(s.title, "Вероятная ИИ-генерация");
      assert.equal(s.attribution, N.labels[label]);
      assert.equal(s.probabilities, probabilities);
    }
});
test("missing classifier does not change an AI verdict", () => {
  const s = N.summary({ area_fraction: 0.01 });
  assert.equal(s.title, "Вероятная ИИ-генерация");
  assert.equal(s.attribution, "Источник генерации недоступен");
  assert.equal(s.probabilities, null);
});
test("rendered verdict uses unrounded one percent threshold and preserves raw mask", async () => {
  for (const area_fraction of [0.009999, 0.01, 0.010001]) {
    const ui = page();
    await ui.select(image("threshold.png"));
    ui.requests[0].respond({
      ...result("unchanged-mask"),
      area_fraction,
      manipulated: area_fraction < 0.01,
      edit_source: {
        label: "non-ai",
        probabilities: {
          ps: 0.3,
          flux1dev: 0.1,
          flux1filldev: 0.1,
          "non-ai": 0.5,
        },
      },
    });
    await tick();
    const positive = area_fraction >= 0.01;
    assert.equal(
      ui.get("result-title").textContent,
      positive ? "Вероятная ИИ-генерация" : "Вероятно, настоящее изображение",
    );
    assert.equal(ui.get("verdict-badge").textContent, "Результат проверки");
    assert.equal(
      ui.get("edit-source").textContent,
      positive
        ? "Нет уверенности в источнике генерации"
        : "Источник генерации не определяется",
    );
    assert.equal(ui.get("probability-details").hidden, !positive);
    assert.equal(ui.get("area-value").textContent, positive ? "1 %" : "< 1 %");
    assert.equal(
      ui.get("download-mask").href,
      "data:image/png;base64,unchanged-mask",
    );
    assert.ok(ui.viewer.mask);
    assert.equal(ui.get("region-count").textContent, "1");
  }
});
test("ordinary findings avoid redundant explanations and keep probability details collapsed", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  ui.requests[0].respond({
    ...result("raw"),
    edit_source: {
      label: "ps",
      probabilities: { ps: 1, flux1dev: 0, flux1filldev: 0, "non-ai": 0 },
    },
  });
  await tick();
  assert.equal(ui.get("result-description"), undefined);
  assert.doesNotMatch(html, /class="disclaimer"/);
  assert.equal(ui.get("attribution-note").hidden, true);
  assert.equal(ui.get("edit-source").textContent, "Редактирование в Photoshop");
  assert.equal(ui.get("probability-details").hidden, false);
  assert.equal(ui.get("probability-details").open, false);
  assert.equal(ui.get("class-probabilities").children.length, 4);
});
test("probabilities need all four finite normalized values", () => {
  assert.equal(
    N.validProbabilities({
      ps: 0.1,
      flux1dev: 0.2,
      flux1filldev: 0.3,
      "non-ai": 0.4,
    }),
    true,
  );
  for (const p of [
    null,
    {},
    { ps: NaN },
    { ps: 1, flux1dev: 1, flux1filldev: 0, "non-ai": 0 },
  ])
    assert.equal(N.validProbabilities(p), false);
});
test("camera fit and focus preserve native bounds and clamp zoom", () => {
  const c = new N.Camera();
  Object.assign(c, { width: 800, height: 600, iw: 1024, ih: 680 });
  c.fit();
  const original = c.scale;
  c.focus({ x: 400, y: 250, width: 30, height: 20 });
  assert.ok(c.scale > original);
  c.zoom(100);
  assert.equal(c.scale, 8);
  c.zoom(0.00001);
  assert.equal(c.scale, original);
  assert.equal(
    N.validBox({ x: 1020, y: 0, width: 20, height: 1 }, 1024, 680),
    false,
  );
});
function realViewer(document) {
  const canvas = element();
  const bounds = { left: 30, top: 40, width: 800, height: 600 };
  const context = Object.fromEntries(
    [
      "setTransform",
      "clearRect",
      "save",
      "drawImage",
      "restore",
      "setLineDash",
      "strokeRect",
    ].map((name) => [name, () => {}]),
  );
  canvas.getContext = () => context;
  canvas.getBoundingClientRect = () => bounds;
  const wheelOptions = [];
  const listen = canvas.addEventListener;
  canvas.addEventListener = (type, callback, options) => {
    listen(type, callback);
    if (type === "wheel") wheelOptions.push(options);
  };
  const window = { devicePixelRatio: 1 };
  runInNewContext(
    readFileSync(join(__dirname, "../frontend/viewer.js"), "utf8"),
    {
      window,
      document,
      ResizeObserver: class {
        observe() {}
      },
    },
  );
  const zooms = [];
  const viewer = new window.NonSlop.Viewer(canvas, (zoom) => zooms.push(zoom));
  return { viewer, canvas, bounds, zooms, wheelOptions };
}
test("fitted image size stays unchanged while zoom starts and resets at 100 percent", () => {
  const { viewer, bounds, zooms } = realViewer();
  viewer.setImage({ naturalWidth: 3000, naturalHeight: 2000 });
  assert.equal(viewer.camera.scale, 776 / 3000);
  assert.equal(zooms.at(-1), 100);
  viewer.zoom(1.25);
  assert.equal(zooms.at(-1), 125);
  viewer.fit();
  assert.equal(zooms.at(-1), 100);
  bounds.width = 640;
  bounds.height = 480;
  viewer.resize();
  assert.equal(viewer.camera.scale, 616 / 3000);
  assert.equal(zooms.at(-1), 100);
});
test("trackpad pinch zooms around the cursor and cancels browser zoom", () => {
  const { viewer, canvas, bounds, wheelOptions } = realViewer();
  viewer.setImage({ naturalWidth: 3000, naturalHeight: 2000 });
  viewer.zoom(2);
  const c = viewer.camera;
  const start = c.scale;
  const point = [(320 - c.x) / c.scale, (240 - c.y) / c.scale];
  let prevented = 0;
  const wheel = {
    ctrlKey: true,
    deltaY: -10,
    clientX: bounds.left + 320,
    clientY: bounds.top + 240,
    preventDefault() {
      prevented++;
    },
  };
  assert.equal(wheelOptions[0].passive, false);
  canvas.emit("wheel", wheel);
  assert.equal(prevented, 1);
  assert.ok(Math.abs(c.scale / start - Math.exp(0.1)) < 1e-12);
  assert.ok(Math.abs((320 - c.x) / c.scale - point[0]) < 1e-9);
  assert.ok(Math.abs((240 - c.y) / c.scale - point[1]) < 1e-9);
  canvas.emit("wheel", { ...wheel, deltaY: 10 });
  assert.equal(prevented, 2);
  assert.ok(Math.abs(c.scale - start) < 1e-12);
  canvas.emit("wheel", { ...wheel, ctrlKey: false, deltaY: -100 });
  assert.equal(prevented, 3);
  assert.ok(Math.abs(c.scale / start - Math.exp(0.2)) < 1e-12);
});
test("wheel and pinch leave browser behavior alone without an image", () => {
  const { viewer, canvas, zooms } = realViewer();
  let prevented = false;
  for (const ctrlKey of [false, true])
    canvas.emit("wheel", {
      ctrlKey,
      deltaY: -100,
      preventDefault() {
        prevented = true;
      },
    });
  assert.equal(prevented, false);
  assert.equal(viewer.camera.scale, 1);
  assert.deepEqual(zooms, []);
});
test("report export preserves an irregular mask and never draws the ROI rectangle", () => {
  const draws = [];
  const document = {
    createElement(tag) {
      assert.equal(tag, "canvas");
      const canvas = {
        toDataURL(type) {
          assert.equal(type, "image/png");
          assert.equal(this.width, 5);
          assert.equal(this.height, 5);
          return "exported-png";
        },
      };
      let source;
      const context = {
        save() {},
        restore() {},
        drawImage(image, ...bounds) {
          source = image;
          draws.push([image, ...bounds]);
        },
        getImageData: () => ({ data: source.pixels }),
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData: (data) => {
          canvas.pixels = data.data;
        },
        strokeRect: () =>
          assert.fail("The report must export the mask, not the ROI rectangle"),
      };
      canvas.getContext = () => context;
      return canvas;
    },
  };
  const { viewer } = realViewer(document);
  const photo = { naturalWidth: 5, naturalHeight: 5 };
  const pixels = new Uint8ClampedArray(5 * 5 * 4);
  const selected = [6, 7, 8, 11, 16];
  for (const i of selected) pixels[i * 4] = 255;
  viewer.setImage(photo);
  viewer.setMask({ ...photo, pixels }, { x: 1, y: 1, width: 3, height: 3 });
  assert.deepEqual(
    Array.from(viewer.fill.pixels).filter((_, i) => i % 4 === 3),
    Array.from({ length: 25 }, (_, i) => (selected.includes(i) ? 255 : 0)),
  );
  viewer.view = "original";
  for (const overlay of [false, true]) {
    draws.length = 0;
    assert.equal(viewer.exportImage(overlay), "exported-png");
    assert.deepEqual(draws[0], [photo, 0, 0, 5, 5]);
    assert.equal(draws.length, overlay ? 11 : 1);
    if (overlay) {
      assert.equal(draws[1][0], viewer.fill);
      assert.equal(draws.at(-1)[0], viewer.edge);
    }
  }
});
test("PDF keeps the verdict, useful details and robot without technical clutter", async () => {
  const calls = [],
    requests = [];
  class PDF {
    constructor() {
      let pages = 1;
      return new Proxy(this, {
        get: (obj, key) =>
          key === "getNumberOfPages"
            ? () => pages
            : key === "addPage"
              ? () => {
                  pages++;
                  calls.push(["addPage"]);
                }
              : key === "splitTextToSize"
                ? (s) => [s]
                : key === "output"
                  ? () => new Blob(["%PDF-1.3"], { type: "application/pdf" })
                  : (...args) => calls.push([key, ...args]),
      });
    }
  }
  const window = { NonSlop: N, jspdf: { jsPDF: PDF } };
  runInNewContext(
    readFileSync(join(__dirname, "../frontend/pdf-report.js"), "utf8"),
    {
      window,
      Uint8Array,
      btoa,
      fetch: async (url) => {
        requests.push(url);
        return {
          ok: true,
          arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
        };
      },
    },
  );
  for (const [area_fraction, edit_source, title, attribution] of [
    [
      0,
      null,
      "Вероятно, настоящее изображение",
      "Источник генерации не определяется",
    ],
    [
      0.009999,
      { label: "ps" },
      "Вероятно, настоящее изображение",
      "Источник генерации не определяется",
    ],
    [
      0.01,
      { label: "ps" },
      "Вероятная ИИ-генерация",
      "Редактирование в Photoshop",
    ],
    [
      0.010001,
      { label: "flux1dev" },
      "Вероятная ИИ-генерация",
      "Генеративное редактирование",
    ],
    [
      0.01,
      { label: "non-ai" },
      "Вероятная ИИ-генерация",
      "Способ изменения определить не удалось.",
    ],
    [
      0.01,
      { label: "non-ai", empty_view: true },
      "Вероятная ИИ-генерация",
      "Способ изменения определить не удалось.",
    ],
    [
      0.01,
      null,
      "Вероятная ИИ-генерация",
      "Способ изменения определить не удалось.",
    ],
  ]) {
    calls.length = 0;
    const blob = await window.NonSlopPDF.create(
      {
        ...result("x"),
        area_fraction,
        edit_source,
        model: "<script>bad()</script>",
        checkpoint_sha256: { A: "private-checkpoint-hash" },
        device: "private-gpu-device",
        roi: { x: 111, y: 222, width: 333, height: 444 },
      },
      "photo.png",
      "original-png",
      "overlay-png",
      "now",
    );
    assert.equal(blob.type, "application/pdf");
    assert.equal(calls.filter((c) => c[0] === "addPage").length, 0);
    assert.equal(
      calls.filter((c) => c[0] === "addImage").length,
      area_fraction === 0 ? 2 : 3,
    );
    assert.ok(
      calls.some((c) => c[0] === "addFont" && c[1] === "DejaVuSans.ttf"),
    );
    assert.ok(calls.some((c) => c[0] === "text" && c[1].includes(title)));
    assert.equal(
      JSON.stringify(calls).includes(attribution),
      area_fraction >= 0.01,
    );
    assert.ok(JSON.stringify(calls).includes("Non Slop"));
    assert.equal(
      JSON.stringify(calls).includes("Цветом выделены найденные области."),
      area_fraction > 0,
    );
    assert.ok(
      !JSON.stringify(calls).includes(
        "Автоматическая проверка может ошибаться",
      ),
    );
    if (area_fraction > 0 && area_fraction < 0.01)
      assert.ok(JSON.stringify(calls).includes("Выделено: < 1 %"));
    for (const internal of [
      "private-checkpoint-hash",
      "private-gpu-device",
      "<script>bad()",
      "SHA256",
      "ROI",
      " px",
      "Время модели",
      "Параметры проверки",
    ])
      assert.ok(!JSON.stringify(calls).includes(internal), internal);
    for (const image of calls.filter((c) => c[0] === "addImage")) {
      assert.ok(image[4] >= 0 && image[5] > 0 && image[6] > 0);
      assert.ok(image[4] + image[6] <= 250 + 1e-6);
    }
  }
  assert.deepEqual(requests, ["/vendor/DejaVuSans.ttf", "/robot-icon.png"]);
});
