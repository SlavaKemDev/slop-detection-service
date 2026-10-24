const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

const html = readFileSync(join(__dirname, "../frontend/index.html"), "utf8");
const script = readFileSync(join(__dirname, "../frontend/app.js"), "utf8");
const tick = () => new Promise(setImmediate);
const image = (name) => new File(["image"], name, { type: "image/png" });
const result = (name) => ({ manipulated: true, area_fraction: 0.5, inference_ms: 10,
  mask_base64: `${name}-mask`, overlay_base64: `${name}-overlay`, width: 20, height: 10 });

function element(tag = "") {
  const listeners = {};
  const classes = new Set();
  return {
    hidden: /\bhidden\b/.test(tag), disabled: false, dataset: {}, style: {},
    complete: true, naturalWidth: 20, naturalHeight: 10,
    rect: { left: 36, top: 60, width: 200, height: 100 },
    getBoundingClientRect() { return this.rect; },
    classList: { add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      toggle: (name, active) => active ? classes.add(name) : classes.delete(name) },
    addEventListener(type, callback) { (listeners[type] ??= []).push(callback); },
    emit(type, event = {}) { for (const callback of listeners[type] ?? []) callback(event); },
    click() { if (!this.disabled) this.emit("click"); },
    contains(target) { return target === this; },
    setAttribute(name, value) { this[name] = value; },
    removeAttribute(name) { delete this[name]; },
  };
}

function page(corrupt = false) {
  const nodes = new Map([...html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)]
    .map(([tag, id]) => [id, element(tag)]));
  const views = [...html.matchAll(/data-view="([^"]+)"/g)]
    .map(([, view]) => Object.assign(element(), { dataset: { view } }));
  const requests = [], revoked = [], timers = new Map();
  let timerId = 0;
  const get = (id) => nodes.get(id);
  const window = element();
  get("image-stage").rect = { left: 20, top: 44, width: 232, height: 132 };
  runInNewContext(script, {
    document: { getElementById: get, querySelectorAll: () => views }, window,
    AbortController, FormData,
    setTimeout: (callback, delay) => { timers.set(++timerId, { callback, delay }); return timerId; },
    clearTimeout: (id) => timers.delete(id),
    localStorage: { getItem() { throw new Error("mode preferences must not be read"); } },
    URL: { createObjectURL: (file) => `blob:${file.name}`, revokeObjectURL: (url) => revoked.push(url) },
    Image: class {
      naturalWidth = 20; naturalHeight = 10;
      decode() { return corrupt ? Promise.reject(new Error("corrupt")) : Promise.resolve(); }
    },
    fetch: (url, options) => new Promise((resolve, reject) => requests.push({ url, ...options,
      respond: (data, status = 200) => resolve({ ok: status >= 200 && status < 300,
        status, json: async () => data }), reject })),
  });
  return { get, requests, revoked, timers, window, view: (name) => views.find((button) => button.dataset.view === name).click(),
    async acceptJob(jobId = "test-job") {
      assert.equal(requests.at(-1).method, "POST");
      requests.at(-1).respond({ job_id: jobId }, 202);
      await tick();
      assert.equal(requests.at(-1).url, `/api/jobs/${encodeURIComponent(jobId)}`);
      return requests.at(-1);
    },
    async finish(data) {
      const request = await this.acceptJob();
      request.respond({ status: "done", queue_position: null, result: data });
      await tick();
    },
    async poll() {
      assert.equal(timers.size, 1);
      const [id, { callback, delay }] = timers.entries().next().value;
      assert.equal(delay, 1000);
      timers.delete(id);
      callback();
      await tick();
    },
    resize: () => window.emit("resize"), async select(file, drop = false) {
    if (drop) get("dropzone").emit("drop", { preventDefault() {}, dataTransfer: { files: [file] } });
    else { get("file-input").files = [file]; get("file-input").emit("change"); }
    await tick();
  } };
}

for (const drop of [false, true]) {
  test(`${drop ? "drop" : "file input"} starts one analysis with the selected file`, async () => {
    const ui = page(), file = image("sample.png");
    await ui.select(file, drop);
    assert.equal(ui.requests.length, 1);
    assert.equal(ui.requests[0].url, "/api/analyze");
    assert.equal(ui.requests[0].method, "POST");
    assert.equal(ui.requests[0].body.get("file"), file);
    assert.equal(ui.get("analyzing-state").hidden, false);
    assert.equal(ui.get("analyzing-label").textContent, "Загружаем изображение...");
  });
}

test("clear resets the workspace and an old response cannot replace a new analysis", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  const oldStatus = await ui.acceptJob("first-job");
  ui.get("clear-file").click();
  assert.equal(oldStatus.signal.aborted, true);
  assert.equal(ui.get("empty-state").hidden, false);
  for (const id of ["toolbar", "results", "analyzing-state", "original-image", "result-image"])
    assert.equal(ui.get(id).hidden, true, id);
  assert.equal(ui.get("original-image").src, undefined);
  assert.equal(ui.get("download-mask").href, undefined);
  assert.equal(ui.get("file-input").disabled, false);
  assert.deepEqual(ui.revoked, ["blob:first.png"]);
  await ui.select(image("second.png"));
  const newStatus = await ui.acceptJob("second-job");
  assert.equal(ui.requests.length, 4);
  oldStatus.respond({ status: "done", queue_position: null, result: result("old") });
  await tick();
  assert.equal(ui.get("original-image").src, "blob:second.png");
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("analyzing-state").hidden, false);
  newStatus.respond({ status: "done", queue_position: null, result: result("new") });
  await tick();
  assert.equal(ui.get("result-image").src, "data:image/png;base64,new-overlay");
  assert.equal(ui.get("download-mask").download, "second-nonslop-mask.png");
  ui.get("clear-file").click();
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("result-image").src, undefined);
  assert.equal(ui.get("download-mask").href, undefined);
  assert.deepEqual(ui.revoked, ["blob:first.png", "blob:second.png"]);
});

test("polling shows queue positions and processing before the nested result", async () => {
  const ui = page();
  await ui.select(image("queued.png"));
  const status = await ui.acceptJob("job/with spaces");
  status.respond({ status: "pending", queue_position: 3 });
  await tick();
  assert.equal(ui.get("analyzing-label").textContent, "Позиция в очереди: 3");
  assert.equal(ui.requests.length, 2);
  await ui.poll();
  ui.requests.at(-1).respond({ status: "pending", queue_position: 1 });
  await tick();
  assert.equal(ui.get("analyzing-label").textContent, "Позиция в очереди: 1");
  await ui.poll();
  ui.requests.at(-1).respond({ status: "running", queue_position: 0 });
  await tick();
  assert.equal(ui.get("analyzing-label").textContent, "Проверяем изображение...");
  assert.equal(ui.get("results").hidden, true);
  await ui.poll();
  ui.requests.at(-1).respond({ status: "done", queue_position: null, result: result("queued") });
  await tick();
  assert.equal(ui.get("result-image").src, "data:image/png;base64,queued-overlay");
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(ui.timers.size, 0);
});

test("clear stops polling and another upload starts with its own loading label", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  const status = await ui.acceptJob();
  status.respond({ status: "pending", queue_position: 2 });
  await tick();
  ui.get("clear-file").click();
  assert.equal(status.signal.aborted, true);
  await ui.poll();
  assert.equal(ui.requests.length, 2);
  assert.equal(ui.get("analyzing-state").hidden, true);
  await ui.select(image("second.png"));
  assert.equal(ui.get("analyzing-label").textContent, "Загружаем изображение...");
});

test("a failed job and a failed status request show the error and stop polling", async () => {
  for (const httpError of [false, true]) {
    const ui = page();
    await ui.select(image("sample.png"));
    const status = await ui.acceptJob();
    const message = "Не удалось прочитать изображение.";
    status.respond(httpError ? { detail: message } : {
      status: "error", queue_position: null, error: message, error_status: 422,
    }, httpError ? 404 : 200);
    await tick();
    assert.equal(ui.get("error-message").textContent, message);
    assert.equal(ui.get("analyzing-state").hidden, true);
    assert.equal(ui.get("results").hidden, true);
    assert.equal(ui.get("file-input").disabled, false);
    assert.equal(ui.timers.size, 0);
  }
});

test("a corrupt image shows an error without starting analysis", async () => {
  const ui = page(true);
  await ui.select(image("broken.png"));
  assert.equal(ui.requests.length, 0);
  assert.equal(ui.get("error-message").hidden, false);
  assert.equal(ui.get("empty-state").hidden, false);
  assert.equal(ui.get("file-input").disabled, false);
  assert.deepEqual(ui.revoked, ["blob:broken.png"]);
});


test("ROI follows the rendered image bounds and is hidden on the mask view", async () => {
  const ui = page();
  await ui.select(image("sample.png"));
  assert.equal(ui.get("roi-frame").hidden, true);
  await ui.finish({ ...result("roi"), roi: { x: 2, y: 1, width: 8, height: 6 } });
  await tick();
  assert.equal(ui.get("roi-frame").hidden, false);
  assert.equal(ui.get("roi-caption").hidden, false);
  assert.deepEqual(ui.get("roi-frame").style, { left: "36px", top: "26px", width: "80px", height: "60px" });
  const download = ui.get("download-mask").href;
  ui.view("mask");
  assert.equal(ui.get("roi-frame").hidden, true);
  assert.equal(ui.get("roi-caption").hidden, true);
  ui.view("original");
  assert.equal(ui.get("roi-frame").hidden, false);
  ui.view("overlay");
  assert.equal(ui.get("roi-frame").hidden, false);
  assert.equal(ui.get("download-mask").href, download);
  ui.get("result-image").rect = { left: 84, top: 76, width: 100, height: 50 };
  ui.resize();
  assert.deepEqual(ui.get("roi-frame").style, { left: "74px", top: "37px", width: "40px", height: "30px" });
});

test("ROI waits for the normalized image to load and stays hidden after clearing", async () => {
  const ui = page();
  await ui.select(image("rotated.png"));
  ui.get("result-image").complete = false;
  await ui.finish({ ...result("rotated"), original_base64: "normalized", roi: { x: 0, y: 0, width: 20, height: 10 } });
  await tick();
  assert.equal(ui.get("roi-frame").hidden, true);
  ui.get("result-image").complete = true;
  ui.get("result-image").emit("load");
  assert.equal(ui.get("roi-frame").hidden, false);
  ui.get("original-image").naturalWidth = 10;
  ui.get("original-image").naturalHeight = 20;
  ui.view("original");
  assert.equal(ui.get("original-image").src, "data:image/png;base64,normalized");
  assert.equal(ui.get("roi-frame").hidden, true);
  ui.get("original-image").naturalWidth = 20;
  ui.get("original-image").naturalHeight = 10;
  ui.get("original-image").emit("load");
  assert.equal(ui.get("roi-frame").hidden, false);
  ui.get("clear-file").click();
  ui.get("original-image").emit("load");
  ui.resize();
  assert.equal(ui.get("roi-frame").hidden, true);
  assert.equal(ui.get("roi-caption").hidden, true);
});

test("missing or malformed ROI does not prevent showing a valid analysis", async () => {
  for (const roi of [undefined, null, "invalid", {}, { x: -1, y: 0, width: 5, height: 5 },
    { x: 0, y: 0, width: 21, height: 10 }, { x: 0, y: 0, width: 5, height: 0 },
    { x: "0", y: 0, width: 5, height: 5 }, { x: 0, y: 0.5, width: 5, height: 5 },
    { x: NaN, y: 0, width: 5, height: 5 }]) {
    const ui = page();
    await ui.select(image("sample.png"));
    await ui.finish({ ...result("invalid-roi"), roi });
    await tick();
    assert.equal(ui.get("results").hidden, false);
    assert.equal(ui.get("error-message").hidden, true);
    assert.equal(ui.get("roi-frame").hidden, true);
    assert.equal(ui.get("roi-caption").hidden, true);
  }
});

test("selecting another image hides the old ROI during analysis and after an error", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  await ui.finish({ ...result("first"), roi: { x: 2, y: 1, width: 8, height: 6 } });
  await tick();
  assert.equal(ui.get("roi-frame").hidden, false);
  await ui.select(image("second.png"));
  assert.equal(ui.get("roi-frame").hidden, true);
  assert.equal(ui.get("roi-caption").hidden, true);
  assert.equal(ui.get("analyzing-state").hidden, false);
  ui.requests[2].respond({ detail: "Сервис занят. Попробуйте ещё раз." }, 429);
  await tick();
  assert.equal(ui.get("error-message").textContent, "Сервис занят. Попробуйте ещё раз.");
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(ui.get("file-input").disabled, false);
  ui.get("original-image").emit("load");
  assert.equal(ui.get("roi-frame").hidden, true);
  assert.equal(ui.get("roi-caption").hidden, true);
});

test("the header has the search subtitle and no analysis mode controls", () => {
  assert.match(html, /Поиск ИИ-изменений/);
  assert.doesNotMatch(html, /data-mode=|mode-normal|mode-advanced|tile-progress/);
});

test("the edit-source label appears below the verdict without changing mask and ROI", async () => {
  const ui = page();
  await ui.select(image("sample.png"));
  await ui.finish({ ...result("source"),
    edit_source: { label: "flux1filldev", class_id: 2, confidence: 0.91 },
    roi: { x: 2, y: 1, width: 8, height: 6 } });
  await tick();
  assert.equal(ui.get("edit-source").textContent,
    "Вероятно, исходное изображение было изменено с помощью ИИ-инструментов");
  assert.equal(ui.get("edit-source").hidden, false);
  assert.equal(ui.get("roi-frame").hidden, false);
  assert.equal(ui.get("result-image").src, "data:image/png;base64,source-overlay");
  ui.view("mask");
  assert.equal(ui.get("edit-source").hidden, false);
  assert.equal(ui.get("result-image").src, "data:image/png;base64,source-mask");
});

test("all four class probabilities display as percentages without another softmax", async () => {
  const ui = page();
  await ui.select(image("sample.png"));
  await ui.finish({ ...result("probabilities"), edit_source: {
    label: "flux1filldev", probabilities: { ps: 0.07, flux1dev: 0.12, flux1filldev: 0.78, "non-ai": 0.03 },
  } });
  await tick();
  assert.equal(ui.get("class-probabilities").hidden, false);
  assert.equal(ui.get("probability-info").hidden, false);
  assert.equal(ui.get("probability-tooltip").hidden, true);
  assert.equal(ui.get("probabilities-unavailable").hidden, true);
  for (const [label, percent] of [["ps", "7,0 %"], ["flux1dev", "12,0 %"],
    ["flux1filldev", "78,0 %"], ["non-ai", "3,0 %"]]) {
    assert.equal(ui.get("probability-" + label).textContent, percent);
  }
  ui.view("mask");
  assert.equal(ui.get("class-probabilities").hidden, false);
  ui.get("probability-info").emit("pointerenter");
  assert.equal(ui.get("probability-tooltip").hidden, false);
  await ui.select(image("second.png"));
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("probability-tooltip").hidden, true);
  await ui.finish(result("no-probabilities"));
  await tick();
  assert.equal(ui.get("results").hidden, false);
  assert.equal(ui.get("class-probabilities").hidden, true);
  assert.equal(ui.get("probability-info").hidden, true);
  ui.get("clear-file").click();
  assert.equal(ui.get("results").hidden, true);
});

test("empty classification views show unavailable probabilities instead of a fabricated distribution", async () => {
  const ui = page();
  await ui.select(image("empty.png"));
  await ui.finish({ ...result("empty"), manipulated: false, area_fraction: 0,
    edit_source: { label: "non-ai", confidence: null, probabilities: null, empty_view: true } });
  await tick();
  assert.equal(ui.get("results").hidden, false);
  assert.equal(ui.get("class-probabilities").hidden, true);
  assert.equal(ui.get("probabilities-unavailable").hidden, false);
  assert.equal(ui.get("probability-tooltip").hidden, true);
  ui.get("probability-toggle").click();
  assert.equal(ui.get("probability-tooltip").hidden, false);
});

test("probability tooltip opens on hover, keyboard focus and tap and closes on leave, Escape or outside press", async () => {
  const ui = page();
  await ui.select(image("sample.png"));
  await ui.finish({ ...result("tooltip"), edit_source: {
    label: "non-ai", probabilities: { ps: 0.1, flux1dev: 0.1, flux1filldev: 0.1, "non-ai": 0.7 },
  } });
  await tick();
  const trigger = ui.get("probability-toggle"), tooltip = ui.get("probability-tooltip");
  assert.equal(tooltip.hidden, true);
  ui.get("probability-info").emit("pointerenter");
  assert.equal(tooltip.hidden, false);
  assert.equal(trigger["aria-expanded"], "true");
  ui.get("probability-info").emit("pointerleave");
  assert.equal(tooltip.hidden, true);
  trigger.emit("focus");
  assert.equal(tooltip.hidden, false);
  ui.window.emit("keydown", { key: "Escape" });
  assert.equal(tooltip.hidden, true);
  assert.equal(trigger["aria-expanded"], "false");
  trigger.click();
  assert.equal(tooltip.hidden, false);
  ui.window.emit("pointerdown", { target: ui.get("probability-info") });
  assert.equal(tooltip.hidden, false);
  ui.window.emit("pointerdown", { target: ui.get("image-stage") });
  assert.equal(tooltip.hidden, true);
  trigger.emit("focus");
  trigger.emit("blur");
  assert.equal(tooltip.hidden, true);
  trigger.click();
  ui.get("clear-file").click();
  assert.equal(tooltip.hidden, true);
});

test("missing or invalid probabilities do not prevent showing the verdict", async () => {
  for (const probabilities of [undefined, null, {}, { ps: 1 },
    { ps: "0.1", flux1dev: 0.2, flux1filldev: 0.3, "non-ai": 0.4 },
    { ps: NaN, flux1dev: 0.2, flux1filldev: 0.3, "non-ai": 0.4 },
    { ps: -0.1, flux1dev: 0.2, flux1filldev: 0.3, "non-ai": 0.6 },
    { ps: 1.1, flux1dev: 0, flux1filldev: 0, "non-ai": 0 },
    { ps: 0.1, flux1dev: 0.1, flux1filldev: 0.1, "non-ai": 0.1 }]) {
    const ui = page();
    await ui.select(image("sample.png"));
    await ui.finish({ ...result("invalid"), edit_source: { label: "ps", probabilities } });
    await tick();
    assert.equal(ui.get("results").hidden, false);
    assert.equal(ui.get("class-probabilities").hidden, true);
    assert.equal(ui.get("probability-info").hidden, true);
    assert.equal(ui.get("probabilities-unavailable").hidden, true);
    assert.equal(ui.get("error-message").hidden, true);
  }
});

for (const [label, area_fraction, manipulated, title, explanation] of [
  ["non-ai", 0.0999, false, "ИИ-изменения не найдены",
    "Вероятно, изображение не было изменено с помощью ИИ-инструментов"],
  ["non-ai", 0.10, false, "ИИ-изменения не найдены",
    "Вероятно, изображение не было изменено с помощью ИИ-инструментов"],
  ["non-ai", 0.1001, false, "ИИ-изменения не найдены",
    "Вероятно, изображение не было изменено с помощью ИИ-инструментов"],
  ["flux1dev", 0.005, true, "Найдены ИИ-изменения",
    "Вероятно, изображение было сгенерировано с помощью ИИ-инструментов"],
  ["flux1dev", 0.01, true, "Найдены ИИ-изменения",
    "Вероятно, изображение было сгенерировано с помощью ИИ-инструментов"],
]) {
  test(`the API verdict for ${label} at mask fraction ${area_fraction} displays its expected explanation`, async () => {
    const ui = page();
    await ui.select(image("sample.png"));
    await ui.finish({ ...result("verdict"), manipulated, area_fraction,
      edit_source: { label } });
    await tick();
    assert.equal(ui.get("result-title").textContent, title);
    assert.equal(ui.get("edit-source").textContent, explanation);
    assert.equal(ui.get("edit-source").hidden, false);
    assert.equal(ui.get("result-image").src, "data:image/png;base64,verdict-overlay");
    ui.view("mask");
    assert.equal(ui.get("result-image").src, "data:image/png;base64,verdict-mask");
  });
}

for (const [label, text] of [
  ["ps", "Вероятно, изображение было изменено в Photoshop или аналогичной программе"],
  ["flux1dev", "Вероятно, изображение было сгенерировано с помощью ИИ-инструментов"],
  ["flux1filldev", "Вероятно, исходное изображение было изменено с помощью ИИ-инструментов"],
  ["non-ai", "Вероятно, изображение не было изменено с помощью ИИ-инструментов"],
]) {
  test(`edit-source class ${label} displays its explanation`, async () => {
    const ui = page();
    await ui.select(image("sample.png"));
    await ui.finish({ ...result("source"), manipulated: label !== "non-ai",
      area_fraction: 0.10, edit_source: { label } });
    await tick();
    assert.equal(ui.get("edit-source").textContent, text);
    assert.equal(ui.get("edit-source").hidden, false);
  });
}

test("an absent, malformed or unknown edit-source label shows the fallback explanation", async () => {
  for (const edit_source of [undefined, null, {}, { label: null }, { label: 2 }, { label: "  " },
    { label: "Nano Banana" }]) {
    const ui = page();
    await ui.select(image("sample.png"));
    await ui.finish({ ...result("source"), edit_source });
    await tick();
    assert.equal(ui.get("results").hidden, false);
    assert.equal(ui.get("edit-source").hidden, false);
    assert.equal(ui.get("edit-source").textContent, "Не удалось определить источник изменений");
    assert.equal(ui.get("error-message").hidden, true);
  }
});

test("source results are hidden during another analysis and after clearing", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  await ui.finish({ ...result("first"), edit_source: { label: "ps" } });
  await tick();
  assert.equal(ui.get("results").hidden, false);
  await ui.select(image("second.png"));
  assert.equal(ui.get("results").hidden, true);
  await ui.finish(result("second"));
  await tick();
  assert.equal(ui.get("edit-source").hidden, false);
  assert.equal(ui.get("edit-source").textContent, "Не удалось определить источник изменений");
  ui.get("clear-file").click();
  assert.equal(ui.get("results").hidden, true);
});

test("incomplete and network failures release the loading state", async () => {
  for (const networkFailure of [false, true]) {
    const ui = page();
    await ui.select(image("sample.png"));
    if (networkFailure) ui.requests[0].reject(new Error("network unavailable"));
    else await ui.finish({ manipulated: true });
    await tick();
    assert.equal(ui.get("error-message").hidden, false);
    assert.equal(ui.get("analyzing-state").hidden, true);
    assert.equal(ui.get("file-input").disabled, false);
    assert.equal(ui.get("results").hidden, true);
  }
});
