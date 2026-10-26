/* Shared presentation logic and a native-coordinate canvas viewer. No model inference. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.NonSlop = api;
})(typeof window === "undefined" ? this : window, function () {
  "use strict";
  const classes = ["ps", "flux1dev", "flux1filldev", "non-ai"];
  const labels = {
    ps: "Редактирование в Photoshop",
    flux1dev: "Генеративное редактирование",
    flux1filldev: "Дорисовка области",
    "non-ai": "Без признаков ИИ-редактирования",
  };
  const escapeHTML = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const percent = (value) =>
    value >= 0.00995 && value < 0.01
      ? "< 1 %"
      : value > 0 && value < 0.0001
        ? "< 0,01 %"
        : `${(value * 100).toLocaleString("ru-RU", { maximumFractionDigits: 2 })} %`;
  function validBox(box, width, height) {
    return (
      !!box &&
      [box.x, box.y, box.width, box.height, width, height].every(
        Number.isInteger,
      ) &&
      box.x >= 0 &&
      box.y >= 0 &&
      box.width > 0 &&
      box.height > 0 &&
      box.x + box.width <= width &&
      box.y + box.height <= height
    );
  }
  function validProbabilities(p) {
    return (
      !!p &&
      classes.every((k) => Number.isFinite(p[k]) && p[k] >= 0 && p[k] <= 1) &&
      Math.abs(classes.reduce((s, k) => s + p[k], 0) - 1) < 1e-5
    );
  }
  function markerLayout(regions, camera, radius = 14) {
    const placed = [];
    return regions.map((box, index) => {
      if (!validBox(box, camera.iw, camera.ih))
        return { index, visible: false };
      const anchorX = camera.x + (box.x + box.width / 2) * camera.scale;
      const anchorY = camera.y + (box.y + box.height / 2) * camera.scale;
      const visible =
        validBox(box, camera.iw, camera.ih) &&
        anchorX >= 0 &&
        anchorY >= 0 &&
        anchorX <= camera.width &&
        anchorY <= camera.height;
      let x = anchorX,
        y = anchorY;
      if (visible) {
        for (const [dx, dy] of [
          [0, 0],
          [0, -2.3],
          [2.3, 0],
          [-2.3, 0],
          [0, 2.3],
          [2.3, -2.3],
          [-2.3, 2.3],
        ]) {
          x = Math.max(
            radius,
            Math.min(camera.width - radius, anchorX + dx * radius),
          );
          y = Math.max(
            radius,
            Math.min(camera.height - radius, anchorY + dy * radius),
          );
          if (placed.every((p) => Math.hypot(p.x - x, p.y - y) >= radius * 2.1))
            break;
        }
        placed.push({ x, y });
      }
      return { index, x, y, anchorX, anchorY, visible };
    });
  }
  function resultText(data) {
    const s = summary(data);
    return [
      "Non Slop: " + s.title,
      data.explanation?.summary ||
        "Площадь выделения: " + percent(data.area_fraction),
      s.positive ? "Способ обработки: " + s.attribution : null,
    ]
      .filter(Boolean)
      .join("\n");
  }
  function summary(data) {
    const positive = data.area_fraction >= 0.01;
    const source = data.edit_source;
    const unavailable =
      !source || source.empty_view || !classes.includes(source.label);
    const disagreement = positive && !unavailable && source.label === "non-ai";
    return {
      positive,
      disagreement,
      title: positive
        ? "Вероятная ИИ-генерация"
        : "Вероятно, настоящее изображение",
      attribution: !positive
        ? "Источник генерации не определяется"
        : unavailable
          ? "Источник генерации недоступен"
          : disagreement
            ? "Нет уверенности в источнике генерации"
            : labels[source.label],
      note: !positive
        ? ""
        : unavailable
          ? "Не удалось получить оценку источника генерации."
          : disagreement
            ? "Модель не смогла уверенно определить источник генерации."
            : "",
      probabilities:
        positive && !unavailable && validProbabilities(source.probabilities)
          ? source.probabilities
          : null,
    };
  }
  class Camera {
    constructor() {
      this.width = this.height = this.iw = this.ih = 1;
      this.scale = 1;
      this.x = this.y = 0;
    }
    get fitScale() {
      return Math.min(
        (this.width - 24) / this.iw,
        (this.height - 24) / this.ih,
        1,
      );
    }
    get minimum() {
      return Math.max(0.001, this.fitScale);
    }
    fit() {
      this.scale = this.minimum;
      this.x = (this.width - this.iw * this.scale) / 2;
      this.y = (this.height - this.ih * this.scale) / 2;
    }
    clamp() {
      for (const [pos, viewport, image] of [
        ["x", this.width, this.iw],
        ["y", this.height, this.ih],
      ]) {
        const size = image * this.scale;
        this[pos] =
          size <= viewport
            ? (viewport - size) / 2
            : Math.max(viewport - size - 32, Math.min(32, this[pos]));
      }
    }
    zoom(factor, px = this.width / 2, py = this.height / 2) {
      const old = this.scale;
      this.scale = Math.max(this.minimum, Math.min(8, old * factor));
      this.x = px - ((px - this.x) * this.scale) / old;
      this.y = py - ((py - this.y) * this.scale) / old;
      this.clamp();
    }
    focus(box) {
      if (!validBox(box, this.iw, this.ih)) return;
      const pad = Math.max(24, Math.max(box.width, box.height) * 0.15);
      this.scale = Math.max(
        this.minimum,
        Math.min(
          8,
          (this.width - 32) / (box.width + 2 * pad),
          (this.height - 32) / (box.height + 2 * pad),
        ),
      );
      this.x = this.width / 2 - (box.x + box.width / 2) * this.scale;
      this.y = this.height / 2 - (box.y + box.height / 2) * this.scale;
      this.clamp();
    }
  }
  class Viewer {
    constructor(canvas, onZoom) {
      this.canvas = canvas;
      this.context = canvas.getContext("2d");
      this.camera = new Camera();
      this.onZoom = onZoom;
      this.view = "overlay";
      this.color = "#e600a9";
      this.opacity = 0.4;
      this.style = "fill";
      this.showROI = true;
      this.image = null;
      this.mask = null;
      this.roi = null;
      this.drag = null;
      this.comparing = false;
      canvas.addEventListener(
        "wheel",
        (event) => {
          if (!this.image) return;
          event.preventDefault();
          const bounds = canvas.getBoundingClientRect();
          // Trackpad pinch arrives as Ctrl+wheel.
          this.camera.zoom(
            Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.002)),
            event.clientX - bounds.left,
            event.clientY - bounds.top,
          );
          this.draw();
        },
        { passive: false },
      );
      canvas.addEventListener("pointerdown", (event) => {
        if (!this.image || event.button !== 0 || this.drag) return;
        this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
        canvas.setPointerCapture(event.pointerId);
        canvas.classList.add("dragging");
      });
      canvas.addEventListener("pointermove", (event) => {
        if (!this.drag || this.drag.id !== event.pointerId) return;
        this.camera.x += event.clientX - this.drag.x;
        this.camera.y += event.clientY - this.drag.y;
        this.drag.x = event.clientX;
        this.drag.y = event.clientY;
        this.camera.clamp();
        this.draw();
      });
      const stop = (event) => {
        if (this.drag?.id === event.pointerId) {
          this.drag = null;
          canvas.classList.remove("dragging");
        }
      };
      ["pointerup", "pointercancel", "lostpointercapture"].forEach((name) =>
        canvas.addEventListener(name, stop),
      );
      canvas.addEventListener("keydown", (event) => {
        if (!this.image) return;
        if (["+", "="].includes(event.key)) this.camera.zoom(1.25);
        else if (event.key === "-") this.camera.zoom(0.8);
        else if (event.key === "0") this.camera.fit();
        else if (event.key.startsWith("Arrow")) {
          const dirs = {
            ArrowLeft: [40, 0],
            ArrowRight: [-40, 0],
            ArrowUp: [0, 40],
            ArrowDown: [0, -40],
          };
          const d = dirs[event.key];
          if (!d) return;
          this.camera.x += d[0];
          this.camera.y += d[1];
          this.camera.clamp();
        } else return;
        event.preventDefault();
        this.draw();
      });
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe(canvas);
    }
    resize() {
      const rect = this.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const c = this.camera,
        wasFit = Math.abs(c.scale - c.minimum) < 0.0001;
      const cx = (c.width / 2 - c.x) / c.scale,
        cy = (c.height / 2 - c.y) / c.scale;
      c.width = rect.width;
      c.height = rect.height;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(rect.width * dpr);
      this.canvas.height = Math.round(rect.height * dpr);
      if (wasFit) c.fit();
      else {
        c.scale = Math.max(c.minimum, c.scale);
        c.x = c.width / 2 - cx * c.scale;
        c.y = c.height / 2 - cy * c.scale;
        c.clamp();
      }
      this.draw();
    }
    setImage(image) {
      this.comparing = false;
      this.image = image;
      this.mask = null;
      this.fill = this.edge = this.blackEdge = null;
      this.roi = null;
      this.camera.iw = image.naturalWidth;
      this.camera.ih = image.naturalHeight;
      this.resize();
      this.fit();
    }
    setMask(mask, roi) {
      if (
        mask.naturalWidth !== this.camera.iw ||
        mask.naturalHeight !== this.camera.ih
      )
        throw new Error("Размер маски не совпадает с фотографией.");
      this.mask = mask;
      this.roi = validBox(roi, this.camera.iw, this.camera.ih) ? roi : null;
      this.tint();
      this.draw();
    }
    clear() {
      this.comparing = false;
      this.image =
        this.mask =
        this.fill =
        this.edge =
        this.blackEdge =
        this.roi =
          null;
      this.draw();
    }
    fit() {
      this.camera.fit();
      this.draw();
    }
    zoom(factor) {
      this.camera.zoom(factor);
      this.draw();
    }
    focus(box) {
      this.camera.focus(box);
      this.draw();
      this.canvas.scrollIntoView({ block: "center", behavior: "smooth" });
    }
    tint() {
      if (!this.mask) return;
      const w = this.camera.iw,
        h = this.camera.ih;
      const tmp = document.createElement("canvas");
      tmp.width = w;
      tmp.height = h;
      const ctx = tmp.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(this.mask, 0, 0);
      const data = ctx.getImageData(0, 0, w, h).data;
      const fill = ctx.createImageData(w, h),
        edge = ctx.createImageData(w, h),
        black = ctx.createImageData(w, h);
      const rgb = this.color.match(/[a-f0-9]{2}/gi).map((x) => parseInt(x, 16));
      for (let i = 0; i < w * h; i++) {
        if (data[i * 4] === 0) continue;
        const p = i * 4,
          x = i % w;
        fill.data[p] = rgb[0];
        fill.data[p + 1] = rgb[1];
        fill.data[p + 2] = rgb[2];
        fill.data[p + 3] = 255;
        if (
          x === 0 ||
          x === w - 1 ||
          i < w ||
          i >= w * (h - 1) ||
          !data[p - 4] ||
          !data[p + 4] ||
          !data[p - w * 4] ||
          !data[p + w * 4]
        ) {
          edge.data[p] = rgb[0];
          edge.data[p + 1] = rgb[1];
          edge.data[p + 2] = rgb[2];
          edge.data[p + 3] = 255;
          black.data[p] = black.data[p + 1] = black.data[p + 2] = 20;
          black.data[p + 3] = 255;
        }
      }
      const layer = (pixels) => {
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        canvas.getContext("2d").putImageData(pixels, 0, 0);
        return canvas;
      };
      this.fill = layer(fill);
      this.edge = layer(edge);
      this.blackEdge = layer(black);
    }
    paint(ctx, x, y, w, h, view, roi) {
      ctx.save();
      ctx.drawImage(
        view === "mask" && this.mask ? this.mask : this.image,
        x,
        y,
        w,
        h,
      );
      if (this.mask && view === "overlay") {
        if (this.style === "fill") {
          ctx.globalAlpha = this.opacity;
          ctx.drawImage(this.fill, x, y, w, h);
          ctx.globalAlpha = 1;
        }
        // A dark outer edge and bright inner edge stay visible on light/dark backgrounds.
        for (const [dx, dy] of [
          [-1, 0],
          [1, 0],
          [0, -1],
          [0, 1],
          [-1, -1],
          [1, 1],
          [-1, 1],
          [1, -1],
        ])
          ctx.drawImage(this.blackEdge, x + dx, y + dy, w, h);
        ctx.drawImage(this.edge, x, y, w, h);
      }
      if (roi && this.roi && view !== "mask") {
        const b = this.roi,
          sx = w / this.camera.iw,
          sy = h / this.camera.ih;
        ctx.strokeStyle = "#332a14";
        ctx.lineWidth = 3;
        ctx.setLineDash([7, 5]);
        ctx.strokeRect(x + b.x * sx, y + b.y * sy, b.width * sx, b.height * sy);
        ctx.strokeStyle = "#ffcf40";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x + b.x * sx, y + b.y * sy, b.width * sx, b.height * sy);
      }
      ctx.restore();
    }
    draw() {
      const ctx = this.context,
        c = this.camera;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      if (!this.image) return;
      ctx.setTransform(
        this.canvas.width / c.width,
        0,
        0,
        this.canvas.height / c.height,
        0,
        0,
      );
      this.paint(
        ctx,
        c.x,
        c.y,
        c.iw * c.scale,
        c.ih * c.scale,
        this.comparing ? "original" : this.view,
        !this.comparing && this.showROI,
      );
      this.onZoom(Math.round((c.scale / c.minimum) * 100));
      this.onViewport?.(c);
    }
    regionPreview(box, overlay = true, size = 128) {
      if (!validBox(box, this.camera.iw, this.camera.ih)) return "";
      const pad = Math.max(16, 0.2 * Math.max(box.width, box.height));
      const left = Math.max(0, box.x - pad),
        top = Math.max(0, box.y - pad);
      const width = Math.min(this.camera.iw, box.x + box.width + pad) - left;
      const height = Math.min(this.camera.ih, box.y + box.height + pad) - top;
      const canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size * 0.75;
      const ctx = canvas.getContext("2d"),
        scale = Math.min(canvas.width / width, canvas.height / height);
      ctx.fillStyle = "#e9eef3";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      this.paint(
        ctx,
        (canvas.width - width * scale) / 2 - left * scale,
        (canvas.height - height * scale) / 2 - top * scale,
        this.camera.iw * scale,
        this.camera.ih * scale,
        overlay ? "overlay" : "original",
        false,
      );
      return canvas.toDataURL("image/png");
    }
    exportImage(overlay) {
      const canvas = document.createElement("canvas");
      canvas.width = this.camera.iw;
      canvas.height = this.camera.ih;
      this.paint(
        canvas.getContext("2d"),
        0,
        0,
        canvas.width,
        canvas.height,
        overlay ? "overlay" : "original",
        false,
      );
      return canvas.toDataURL("image/png");
    }
  }
  return {
    Camera,
    Viewer,
    summary,
    validBox,
    validProbabilities,
    markerLayout,
    resultText,
    percent,
    escapeHTML,
    classes,
    labels,
  };
});
