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
    classList: { add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      toggle: (name, active) => active ? classes.add(name) : classes.delete(name) },
    addEventListener(type, callback) { (listeners[type] ??= []).push(callback); },
    emit(type, event = {}) { for (const callback of listeners[type] ?? []) callback(event); },
    click() { if (!this.disabled) this.emit("click"); },
    setAttribute(name, value) { this[name] = value; },
    removeAttribute(name) { delete this[name]; },
  };
}

function page(corrupt = false, storage = new Map()) {
  const nodes = new Map([...html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)]
    .map(([tag, id]) => [id, element(tag)]));
  const views = [...html.matchAll(/data-view="([^"]+)"/g)]
    .map(([, view]) => Object.assign(element(), { dataset: { view } }));
  const modes = [...html.matchAll(/id="([^"]+)"[^>]*data-mode="([^"]+)"/g)]
    .map(([, id, mode]) => Object.assign(nodes.get(id), { dataset: { mode } }));
  const requests = [], revoked = [];
  const get = (id) => nodes.get(id);
  runInNewContext(script, {
    document: { getElementById: get, querySelectorAll: (selector) => selector === "[data-view]" ? views : modes }, window: element(),
    AbortController, FormData, TextDecoder,
    localStorage: { getItem: (key) => storage.get(key), setItem: (key, value) => storage.set(key, value) },
    URL: { createObjectURL: (file) => `blob:${file.name}`, revokeObjectURL: (url) => revoked.push(url) },
    Image: class {
      naturalWidth = 20; naturalHeight = 10;
      decode() { return corrupt ? Promise.reject(new Error("corrupt")) : Promise.resolve(); }
    },
    fetch: (url, options) => new Promise((resolve, reject) => requests.push({ url, ...options,
      respond: (data, ok = true) => resolve({ ok, json: async () => data }), reject,
      stream() {
        let controller;
        const body = new ReadableStream({ start(value) { controller = value; } });
        resolve({ ok: true, body });
        return {
          push: (value) => controller.enqueue(typeof value === "string" ? new TextEncoder().encode(value) : value),
          close: () => controller.close(),
        };
      } })),
  });
  return { get, requests, revoked, async select(file, drop = false) {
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
  });
}

test("clear resets the workspace and an old response cannot replace a new analysis", async () => {
  const ui = page();
  await ui.select(image("first.png"));
  ui.get("clear-file").click();
  assert.equal(ui.requests[0].signal.aborted, true);
  assert.equal(ui.get("empty-state").hidden, false);
  for (const id of ["toolbar", "results", "analyzing-state", "original-image", "result-image"])
    assert.equal(ui.get(id).hidden, true, id);
  assert.equal(ui.get("original-image").src, undefined);
  assert.equal(ui.get("download-mask").href, undefined);
  assert.equal(ui.get("file-input").disabled, false);
  assert.deepEqual(ui.revoked, ["blob:first.png"]);
  await ui.select(image("second.png"));
  assert.equal(ui.requests.length, 2);
  ui.requests[0].respond(result("old"));
  await tick();
  assert.equal(ui.get("original-image").src, "blob:second.png");
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("analyzing-state").hidden, false);
  ui.requests[1].respond(result("new"));
  await tick();
  assert.equal(ui.get("result-image").src, "data:image/png;base64,new-overlay");
  assert.equal(ui.get("download-mask").download, "second-sloptrace-mask.png");
  ui.get("clear-file").click();
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("result-image").src, undefined);
  assert.equal(ui.get("download-mask").href, undefined);
  assert.deepEqual(ui.revoked, ["blob:first.png", "blob:second.png"]);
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

test("the mode persists across page reloads and Advanced uses its streaming endpoint", async () => {
  const storage = new Map();
  const first = page(false, storage);
  assert.equal(first.get("mode-normal")["aria-pressed"], "true");
  first.get("mode-advanced").click();
  assert.equal(storage.get("sloptrace-mode"), "advanced");
  const ui = page(false, storage);
  assert.equal(ui.get("mode-advanced")["aria-pressed"], "true");
  assert.equal(ui.get("mode-normal")["aria-pressed"], "false");
  await ui.select(image("advanced.png"));
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.requests[0].url, "/api/analyze?mode=advanced");
  assert.equal(ui.get("mode-normal").disabled, true);
  ui.get("mode-normal").click();
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.get("mode-advanced")["aria-pressed"], "true");
  ui.get("clear-file").click();
  assert.equal(ui.get("mode-normal").disabled, false);
  assert.equal(storage.get("sloptrace-mode"), "advanced");
});

test("blocked localStorage does not prevent selecting an analysis mode", async () => {
  const storage = { get() { throw new Error("blocked"); }, set() { throw new Error("blocked"); } };
  const ui = page(false, storage);
  assert.equal(ui.get("mode-normal")["aria-pressed"], "true");
  ui.get("mode-advanced").click();
  await ui.select(image("advanced.png"));
  assert.equal(ui.requests[0].url, "/api/analyze?mode=advanced");
});

test("Advanced displays live progress from split lines and waits at 100% for the result", async () => {
  const ui = page();
  ui.get("mode-advanced").click();
  await ui.select(image("advanced.png"));
  assert.equal(ui.get("analyzing-label").textContent, "Загружаем изображение…");
  assert.equal(ui.get("tile-progress").hidden, true);
  const stream = ui.requests[0].stream();
  stream.push('{"type":"progress","completed":0,');
  await tick();
  assert.equal(ui.get("tile-progress").hidden, true);
  stream.push('"total":4,"percent":0}\n');
  await tick();
  assert.equal(ui.get("progress-percent").textContent, "0 %");
  assert.equal(ui.get("progress-detail").textContent, "0 из 4 фрагментов");
  stream.push('\n{"type":"progress","completed":1,"total":4,"percent":25}\r\n');
  await tick();
  assert.equal(ui.get("progress-percent").textContent, "25 %");
  assert.equal(ui.get("progress-fill").style.width, "25%");
  assert.equal(ui.get("progress-bar")["aria-valuenow"], "25");
  assert.equal(ui.get("progress-detail").textContent, "1 из 4 фрагментов");
  stream.push('{"type":"progress","completed":4,"total":4,"percent":100}\n');
  await tick();
  assert.equal(ui.get("progress-percent").textContent, "100 %");
  assert.equal(ui.get("analyzing-label").textContent, "Готовим результат…");
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("analyzing-state").hidden, false);
  stream.push(JSON.stringify({ type: "result", result: result("advanced") }));
  stream.close();
  await tick();
  assert.equal(ui.get("result-image").src, "data:image/png;base64,advanced-overlay");
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(ui.get("mode-normal").disabled, false);
});

test("switching mode after a completed analysis reruns the same file once", async () => {
  const ui = page(), file = image("sample.png");
  await ui.select(file);
  ui.requests[0].respond(result("normal"));
  await tick();
  ui.get("mode-advanced").click();
  assert.equal(ui.requests.length, 2);
  assert.equal(ui.requests[1].url, "/api/analyze?mode=advanced");
  assert.equal(ui.requests[1].body.get("file"), file);
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("original-image").hidden, false);
  assert.equal(ui.get("analyzing-state").hidden, false);
  ui.get("mode-advanced").click();
  assert.equal(ui.requests.length, 2);
});

test("clearing an Advanced stream prevents stale progress and results from replacing a new image", async () => {
  const ui = page();
  ui.get("mode-advanced").click();
  await ui.select(image("first.png"));
  const oldStream = ui.requests[0].stream();
  oldStream.push('{"type":"progress","completed":1,"total":4,"percent":25}\n');
  await tick();
  ui.get("clear-file").click();
  assert.equal(ui.requests[0].signal.aborted, true);
  assert.equal(ui.get("analyzing-state").hidden, true);
  await ui.select(image("second.png"));
  oldStream.push('{"type":"progress","completed":3,"total":4,"percent":75}\n' + JSON.stringify({ type: "result", result: result("old") }) + '\n');
  await tick();
  assert.equal(ui.get("original-image").src, "blob:second.png");
  assert.equal(ui.get("results").hidden, true);
  assert.equal(ui.get("tile-progress").hidden, true);
  const newStream = ui.requests[1].stream();
  newStream.push(JSON.stringify({ type: "result", result: result("new") }) + '\n');
  await tick();
  assert.equal(ui.get("result-image").src, "data:image/png;base64,new-overlay");
  assert.equal(ui.get("download-mask").download, "second-sloptrace-mask.png");
});

test("stream errors preserve split UTF-8 text and release the processing state", async () => {
  const ui = page();
  ui.get("mode-advanced").click();
  await ui.select(image("advanced.png"));
  const stream = ui.requests[0].stream();
  const message = "Сервис занят. Попробуйте ещё раз.";
  const bytes = new TextEncoder().encode(JSON.stringify({ type: "error", detail: message }) + '\n');
  const split = bytes.findIndex((byte) => byte > 127) + 1;
  stream.push(bytes.slice(0, split));
  await tick();
  stream.push(bytes.slice(split));
  await tick();
  assert.equal(ui.get("error-message").textContent, message);
  assert.equal(ui.get("error-message").hidden, false);
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(ui.get("mode-normal").disabled, false);
  assert.equal(ui.get("results").hidden, true);
});

for (const [name, response] of [
  ["malformed", "invalid JSON\n"],
  ["incomplete", '{"type":"progress","completed":1,"total":2,"percent":50}\n'],
  ["invalid progress", '{"type":"progress","completed":3,"total":2,"percent":150}\n'],
]) {
  test(`an ${name} Advanced response shows an error`, async () => {
    const ui = page();
    ui.get("mode-advanced").click();
    await ui.select(image("advanced.png"));
    const stream = ui.requests[0].stream();
    stream.push(response);
    stream.close();
    await tick();
    assert.equal(ui.get("error-message").hidden, false);
    assert.equal(ui.get("analyzing-state").hidden, true);
    assert.equal(ui.get("file-input").disabled, false);
  });
}

test("HTTP errors in Advanced show the service error without expecting a stream", async () => {
  const ui = page();
  ui.get("mode-advanced").click();
  await ui.select(image("advanced.png"));
  ui.requests[0].respond({ detail: "Сервис занят. Попробуйте ещё раз." }, false);
  await tick();
  assert.equal(ui.get("error-message").textContent, "Сервис занят. Попробуйте ещё раз.");
  assert.equal(ui.get("analyzing-state").hidden, true);
  assert.equal(ui.get("file-input").disabled, false);
});
