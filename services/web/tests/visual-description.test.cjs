const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");
const tick = () => new Promise(setImmediate);
function setup(enabled = true) {
  const nodes = [],
    pending = [];
  function element(tag) {
    const node = {
      tag,
      children: [],
      handlers: {},
      textContent: "",
      hidden: false,
      disabled: false,
      setAttribute() {},
      append(...children) {
        this.children.push(...children);
      },
      replaceChildren(...children) {
        this.children = children;
      },
      after() {},
      addEventListener(name, callback) {
        this.handlers[name] = callback;
      },
      click() {
        return this.handlers.click();
      },
    };
    nodes.push(node);
    return node;
  }
  const document = {
    createElement: element,
    createTextNode: (text) => ({ textContent: text }),
    getElementById: () => ({ after() {} }),
  };
  const window = {};
  const fetch = async (url, options) => {
    if (url.endsWith("config"))
      return { ok: true, json: async () => ({ enabled }) };
    return new Promise((resolve) => pending.push({ options, resolve }));
  };
  runInNewContext(
    readFileSync(join(__dirname, "../frontend/visual-description.js"), "utf8"),
    {
      document,
      window,
      fetch,
      AbortController,
      FormData,
      Blob,
      Uint8Array,
      atob,
      setTimeout,
      clearTimeout,
    },
  );
  return {
    api: window.NonSlopVisualDescription,
    nodes,
    pending,
    panel: nodes[0],
    button: nodes.find((n) => n.tag === "button"),
    status: nodes[3],
    content: nodes[4],
  };
}
const data = {
  area_fraction: 0.02,
  mask_base64: "AQ==",
  regions: [{ x: 1, y: 2, width: 3, height: 4 }],
};
const file = new Blob(["image"], { type: "image/png" });
test("description is opt-in and hidden without configuration or findings", async () => {
  const ui = setup();
  await tick();
  ui.api.setResult(data, file);
  assert.equal(ui.panel.hidden, false);
  assert.equal(ui.pending.length, 0);
  ui.api.setResult({ ...data, area_fraction: 0, regions: [] }, file);
  assert.equal(ui.panel.hidden, true);
  const disabled = setup(false);
  await tick();
  disabled.api.setResult(data, file);
  assert.equal(disabled.panel.hidden, true);
});
test("description renders literal text and stale response cannot replace a new image", async () => {
  const ui = setup();
  await tick();
  ui.api.setResult(data, file);
  const first = ui.button.click();
  await tick();
  assert.equal(ui.pending[0].options.body.has("mask"), true);
  ui.api.reset();
  ui.pending[0].resolve({
    ok: true,
    json: async () => ({ summary: "stale", regions: [] }),
  });
  await first;
  assert.equal(ui.content.children.length, 0);
  assert.equal(ui.pending[0].options.signal.aborted, true);
  ui.api.setResult(data, file);
  const second = ui.button.click();
  await tick();
  ui.pending[1].resolve({
    ok: true,
    json: async () => ({
      summary: "<img onerror=bad()>",
      regions: [
        { index: 0, subject: "<script>", description: "visible content" },
      ],
    }),
  });
  await second;
  assert.equal(ui.content.children[0].textContent, "<img onerror=bad()>");
  assert.equal(ui.content.children[1].children[0].textContent, "1. <script>");
  assert.equal(ui.content.children[1].children.length, 1);
  assert.equal(ui.status.textContent, "");
  assert.equal(ui.button.hidden, true);
});
test("provider failure leaves retry available", async () => {
  const ui = setup();
  await tick();
  ui.api.setResult(data, file);
  const request = ui.button.click();
  await tick();
  ui.pending[0].resolve({
    ok: false,
    json: async () => ({ detail: "Unavailable" }),
  });
  await request;
  assert.equal(ui.button.disabled, false);
  assert.equal(ui.button.textContent, "Повторить описание");
  assert.equal(ui.status.textContent, "Unavailable");
});
