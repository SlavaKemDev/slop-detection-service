const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");
const N = require("../frontend/viewer.js");
const html = readFileSync(join(__dirname, "../frontend/index.html"), "utf8");
const script = readFileSync(join(__dirname, "../frontend/app.js"), "utf8");
const tick = () => new Promise(setImmediate);

test("queued job reports pending/running and renders final mask", async () => {
  const ui = page();
  await ui.select(image("queued.png"));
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
    disabled: false,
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
  };
}
function page(corrupt = false) {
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
    revoked = [],
    timers = new Map();
  let timerId = 0,
    viewer;
  class MockViewer {
    constructor() {
      viewer = this;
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
      naturalWidth = 20;
      naturalHeight = 10;
      decode() {
        return corrupt
          ? Promise.reject(new Error("corrupt"))
          : Promise.resolve();
      }
    },
    fetch: (url, options) =>
      new Promise((resolve, reject) =>
        requests.push({
          url,
          ...options,
          respond: (data, ok = true, status = 200) =>
            resolve({ ok, status, json: async () => data }),
          reject,
        }),
      ),
  });
  return {
    get,
    requests,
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
test("error releases controls and retry submits same file", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  ui.requests[0].respond({ detail: "Busy" }, false);
  await tick();
  assert.equal(ui.get("retry").hidden, false);
  assert.equal(ui.get("error-message").textContent, "Busy");
  ui.get("retry").click();
  assert.equal(ui.requests.length, 2);
  ui.get("clear-file").click();
});
test("invalid response never reveals downloads", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  ui.requests[0].respond({ ...result("x"), width: -1 });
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
test("ROI and views never change mask download; focus uses result bounds", async () => {
  const ui = page();
  await ui.select(image("a.png"));
  const r = result("raw");
  ui.requests[0].respond({ ...r, roi: r.findings_bounds });
  await tick();
  const href = ui.get("download-mask").href;
  ui.views[2].click();
  assert.equal(ui.get("show-roi").disabled, true);
  ui.get("focus-findings").click();
  assert.deepEqual(ui.viewer.focused, r.findings_bounds);
  assert.equal(ui.get("download-mask").href, href);
});
test("non-ai cannot hide a nonempty mask", () => {
  const s = N.summary({
    area_fraction: 0.1,
    manipulated: false,
    edit_source: { label: "non-ai" },
  });
  assert.equal(s.positive, true);
  assert.equal(s.disagreement, true);
});
test("empty classifier view is unavailable, not authentic", () => {
  const s = N.summary({
    area_fraction: 0.1,
    edit_source: { label: "non-ai", empty_view: true },
  });
  assert.equal(s.attribution, "Не удалось определить");
  assert.equal(s.probabilities, null);
});
test("empty mask explains that attribution is not applicable", () => {
  for (const source of [
    null,
    { label: "non-ai", empty_view: true },
    {
      label: "ps",
      probabilities: { ps: 1, flux1dev: 0, flux1filldev: 0, "non-ai": 0 },
    },
  ]) {
    const s = N.summary({ area_fraction: 0, edit_source: source });
    assert.equal(s.attribution, "Способ изменения не определяется");
    assert.equal(s.note, "Модель не выделила подозрительных областей.");
    assert.equal(s.probabilities, null);
    assert.equal(s.disagreement, false);
  }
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
test("PDF export embeds images and Cyrillic font with no external requests", async () => {
  const calls = [],
    requests = [];
  class PDF {
    constructor() {
      return new Proxy(this, {
        get: (obj, key) =>
          key === "splitTextToSize"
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
  const blob = await window.NonSlopPDF.create(
    {
      ...result("x"),
      model: "<script>bad()</script>",
      checkpoint_sha256: { A: "abc" },
    },
    "photo.png",
    "original-png",
    "overlay-png",
    "now",
    { opacity: 0.4 },
  );
  assert.equal(blob.type, "application/pdf");
  assert.deepEqual(requests, ["/vendor/DejaVuSans.ttf"]);
  assert.equal(calls.filter((c) => c[0] === "addPage").length, 1);
  assert.equal(calls.filter((c) => c[0] === "addImage").length, 2);
  assert.ok(calls.some((c) => c[0] === "addFont" && c[1] === "DejaVuSans.ttf"));
  assert.ok(JSON.stringify(calls).includes("abc"));
});
