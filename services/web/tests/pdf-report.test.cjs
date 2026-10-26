const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");
const N = require("../frontend/viewer.js");
const jspdf = require("../frontend/vendor/jspdf.umd.min.js");
const png =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC";

function exporter() {
  const window = { NonSlop: N, jspdf };
  const font = readFileSync(
    join(__dirname, "../frontend/vendor/DejaVuSans.ttf"),
  );
  runInNewContext(
    readFileSync(join(__dirname, "../frontend/pdf-report.js"), "utf8"),
    {
      window,
      Uint8Array,
      btoa,
      fetch: async (url) => ({
        ok: true,
        arrayBuffer: async () =>
          url.endsWith(".ttf")
            ? font.buffer.slice(
                font.byteOffset,
                font.byteOffset + font.byteLength,
              )
            : Uint8Array.from(
                readFileSync(join(__dirname, "../frontend/robot-icon.png")),
              ).buffer,
      }),
    },
  );
  return window.NonSlopPDF.create;
}
function fixture(count) {
  return {
    width: 1024,
    height: 678,
    area_fraction: 0.02,
    region_count: count,
    model: "test-fixture",
    device: "cpu",
    inference_ms: 1,
    explanation: {
      version: 1,
      summary: "Модель выделила " + count + " областей.",
      caveat: "Описание маски, не доказанных правок.",
      location_method: "Сетка 3×3.",
      listed_count: Math.min(count, 50),
      total_count: count,
      regions: Array.from({ length: Math.min(count, 50) }, (_, i) => ({
        index: i,
        text:
          "Область " +
          (i + 1) +
          ": в центральной правой части; площадь выделенных пикселей — 0,01% кадра.",
      })),
    },
  };
}
test("real PDF exporter paginates fifty descriptions and remains a valid PDF", async () => {
  const create = exporter();
  for (const [count, minPages] of [
    [0, 1],
    [1, 1],
    [121, 3],
  ]) {
    const blob = await create(
      fixture(count),
      "test.png",
      png,
      png,
      "test-date",
      { mask_color: "#e600a9", opacity: 0.4, style: "fill" },
    );
    const raw = Buffer.from(await blob.arrayBuffer()).toString("latin1");
    assert.ok(raw.startsWith("%PDF-"));
    assert.ok((raw.match(/\/Type \/Page\b/g) || []).length >= minPages);
    assert.ok(!raw.includes("/JavaScript"));
  }
});
test("numbered PDF links open four detail pages with links back to overview", async () => {
  const data = fixture(4);
  data.regions = Array.from({ length: 4 }, (_, index) => ({
    x: 100 + index * 150,
    y: 200,
    width: 90,
    height: 80,
  }));
  const details = data.regions.map((_, index) => ({
    index,
    original: png,
    overlay: png,
  }));
  const blob = await exporter()(
    data,
    "four.png",
    png,
    png,
    "test-date",
    details,
  );
  const raw = Buffer.from(await blob.arrayBuffer()).toString("latin1");
  assert.equal((raw.match(/\/Type \/Page\b/g) || []).length, 5);
  assert.equal((raw.match(/\/Subtype \/Link\b/g) || []).length, 8);
  assert.equal((raw.match(/\/Dest \[/g) || []).length, 8);
  assert.ok(!raw.includes("/JavaScript"));
});
module.exports = { exporter, fixture, png };
