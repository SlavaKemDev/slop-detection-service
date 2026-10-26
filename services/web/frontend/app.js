"use strict";
const $ = (id) => document.getElementById(id);
const N = window.NonSlop;
const MAX_PIXELS = 24_000_000;
const input = $("file-input");
const dropzone = $("dropzone");
const viewer = new N.Viewer($("inspection-canvas"), (zoom) => {
  $("zoom-value").textContent = zoom + "%";
});
let file = null,
  result = null,
  busy = false,
  reading = false,
  originalURL = null;
let pendingRequest = null,
  generation = 0,
  completedAt = null;
let activeRegion = -1,
  hoverRegion = -1,
  markerButtons = [],
  regionCards = [];
viewer.onViewport = updateRegionMarkers;

function updateRegionMarkers(camera = viewer.camera) {
  const visible =
    !!result &&
    !viewer.comparing &&
    viewer.view === "overlay" &&
    $("show-numbers").checked;
  $("region-markers").hidden = !visible;
  $("region-highlight").hidden = true;
  if (!camera || !result) return;
  const regions = result.regions || [];
  const layout = N.markerLayout(regions, camera);
  markerButtons.forEach((button, index) => {
    const point = layout[index];
    button.hidden = !point?.visible;
    if (point) {
      button.style.left = point.x + "px";
      button.style.top = point.y + "px";
    }
    button.setAttribute("aria-pressed", String(index === activeRegion));
    button.classList.toggle("hovered", index === hoverRegion);
  });
  regionCards.forEach((card, index) => {
    card.setAttribute("aria-pressed", String(index === activeRegion));
    card.classList.toggle("hovered", index === hoverRegion);
  });
  const box = regions[hoverRegion >= 0 ? hoverRegion : activeRegion];
  if (
    !viewer.comparing &&
    viewer.view === "overlay" &&
    box &&
    N.validBox(box, result.width, result.height)
  ) {
    const highlight = $("region-highlight");
    highlight.hidden = false;
    Object.assign(highlight.style, {
      left: camera.x + box.x * camera.scale + "px",
      top: camera.y + box.y * camera.scale + "px",
      width: box.width * camera.scale + "px",
      height: box.height * camera.scale + "px",
    });
  }
}
function selectRegion(index, fromMarker = false) {
  const region = result?.regions?.[index];
  if (!region || !N.validBox(region, result.width, result.height)) return;
  activeRegion = index;
  hoverRegion = -1;
  stopCompare();
  setView("overlay");
  viewer.focus(region);
  updateRegionMarkers();
  if (fromMarker && regionCards[index])
    $("regions").scrollTop = regionCards[index].offsetTop;
}
function stopCompare() {
  viewer.comparing = false;
  $("hold-original").setAttribute("aria-pressed", "false");
  viewer.draw();
  updateRegionMarkers();
}
function startCompare() {
  if (!result || busy || viewer.view === "original") return;
  viewer.comparing = true;
  $("hold-original").setAttribute("aria-pressed", "true");
  viewer.draw();
  updateRegionMarkers();
}

function loadImage(src) {
  const image = new Image();
  image.src = src;
  return image.decode().then(() => image);
}
function showError(message = "") {
  $("error-message").textContent = message;
  $("error-message").hidden = !message;
  $("retry").hidden = !message || !file || busy || reading;
}
function updateControls() {
  input.disabled = busy || reading;
  $("choose-file").disabled = busy || reading;
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.disabled = busy || reading;
  });
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.disabled = busy || !result;
  });
  $("download-report").disabled = !result || busy;
  $("hold-original").disabled = !result || busy || viewer.view === "original";
  $("copy-result").disabled = !result || busy;
  $("analyzing-state").hidden = !busy;
  $("result-placeholder").hidden = !busy;
  $("image-stage").setAttribute("aria-busy", String(busy));
  $("retry").hidden =
    !$("error-message").textContent || !file || busy || reading;
}
function resetResult() {
  window.NonSlopVisualDescription?.reset();
  result = null;
  activeRegion = hoverRegion = -1;
  markerButtons = [];
  regionCards = [];
  $("region-markers").replaceChildren();
  $("region-highlight").hidden = true;
  $("copy-status").textContent = "";
  $("copy-fallback").hidden = true;
  stopCompare();
  completedAt = null;
  $("results").hidden = true;
  $("result-placeholder").hidden = false;
  $("display-options").hidden = true;
  $("viewer-legend").hidden = true;
  $("regions").replaceChildren();
  $("explanation-panel").hidden = true;
  $("explanation-summary").textContent = "";
  $("class-probabilities").replaceChildren();
  $("probability-details").open = false;
  $("download-mask").removeAttribute("href");
}
function clearFile() {
  generation++;
  pendingRequest?.abort();
  pendingRequest = null;
  file = null;
  busy = reading = false;
  input.value = "";
  if (originalURL) URL.revokeObjectURL(originalURL);
  originalURL = null;
  viewer.clear();
  resetResult();
  showError();
  $("loaded-workspace").hidden = true;
  $("empty-state").hidden = false;
  $("intro").hidden = $("examples").hidden = false;
  dropzone.classList.remove("has-image", "dragging");
  updateControls();
}
function setView(view) {
  viewer.comparing = false;
  $("hold-original").setAttribute("aria-pressed", "false");
  viewer.view = view;
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.classList.toggle("selected", button.dataset.view === view);
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  });
  const mask = view === "mask",
    original = view === "original";
  $("mask-color").disabled =
    $("mask-style").disabled =
    $("mask-opacity").disabled =
      mask || original;
  $("roi-legend").disabled = mask || !viewer.roi;
  $("roi-legend").setAttribute("aria-pressed", String(viewer.showROI));
  $("mask-legend").style.visibility = mask || original ? "hidden" : "visible";
  $("roi-legend").style.visibility = mask || !viewer.roi ? "hidden" : "visible";
  $("viewer-legend").hidden = !result;
  viewer.draw();
  updateControls();
  updateRegionMarkers();
}
async function selectFile(candidate) {
  if (!candidate || busy || reading) return;
  showError();
  if (!/^image\/(jpeg|png|webp)$/.test(candidate.type))
    return showError("Выберите JPG, PNG или WebP.");
  if (candidate.size > 20 * 1024 * 1024)
    return showError("Размер файла превышает 20 МиБ.");
  const token = ++generation;
  reading = true;
  updateControls();
  const url = URL.createObjectURL(candidate);
  try {
    const preview = await loadImage(url);
    if (token !== generation) {
      URL.revokeObjectURL(url);
      return;
    }
    if (preview.naturalWidth * preview.naturalHeight > MAX_PIXELS)
      throw new Error(
        `Изображение должно содержать не более ${MAX_PIXELS / 1_000_000} мегапикселей.`,
      );
    if (originalURL) URL.revokeObjectURL(originalURL);
    originalURL = url;
    file = candidate;
    resetResult();
    $("empty-state").hidden = $("intro").hidden = $("examples").hidden = true;
    $("loaded-workspace").hidden = false;
    dropzone.classList.add("has-image");
    $("file-name").textContent = candidate.name;
    $("dimensions").textContent =
      preview.naturalWidth + " × " + preview.naturalHeight + " px";
    viewer.setImage(preview);
    setView("original");
  } catch (error) {
    URL.revokeObjectURL(url);
    if (token === generation)
      showError(
        error.message.includes("мегапикселей")
          ? error.message
          : "Не удалось прочитать изображение. Выберите другой файл.",
      );
    return;
  } finally {
    if (token === generation) {
      reading = false;
      updateControls();
    }
  }
  if (token === generation) await analyzeImage();
}
function regionButtons(data) {
  const container = $("regions");
  container.replaceChildren();
  markerButtons = [];
  regionCards = [];
  $("region-markers").replaceChildren();
  const regions = Array.isArray(data.regions) ? data.regions : [];
  regions.forEach((region, index) => {
    if (!N.validBox(region, data.width, data.height)) return;
    const button = document.createElement("button");
    button.className = "region-item";
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    const name = document.createElement("span"),
      area = document.createElement("span");
    name.textContent = "Область " + (index + 1);
    area.textContent = N.percent(region.pixels / (data.width * data.height));
    button.append(name, area);
    const description =
      data.explanation?.version === 1
        ? data.explanation.regions?.find((item) => item.index === index)
        : null;
    if (description) {
      const copy = document.createElement("span");
      copy.className = "region-copy";
      const location = document.createElement("span");
      location.className = "region-location";
      location.textContent = description.location;
      copy.append(name, area, location);
      button.replaceChildren(copy);
      if (typeof viewer.regionPreview === "function") {
        const thumbnail = document.createElement("img");
        thumbnail.src = viewer.regionPreview(region);
        thumbnail.alt = "";
        button.replaceChildren(thumbnail, copy);
      }
      button.setAttribute(
        "aria-label",
        description.text + " Приблизить область.",
      );
    }
    button.addEventListener("click", () => selectRegion(index));
    const marker = document.createElement("button");
    marker.type = "button";
    marker.className = "region-marker";
    marker.textContent = String(index + 1);
    marker.setAttribute(
      "aria-label",
      "Область " + (index + 1) + ": приблизить",
    );
    marker.addEventListener("click", () => selectRegion(index, true));
    for (const item of [button, marker]) {
      item.addEventListener("mouseenter", () => {
        hoverRegion = index;
        updateRegionMarkers();
      });
      item.addEventListener("mouseleave", () => {
        hoverRegion = -1;
        updateRegionMarkers();
      });
      item.addEventListener("focus", () => {
        hoverRegion = index;
        updateRegionMarkers();
      });
      item.addEventListener("blur", () => {
        hoverRegion = -1;
        updateRegionMarkers();
      });
    }
    markerButtons[index] = marker;
    regionCards[index] = button;
    $("region-markers").append(marker);
    container.append(button);
  });
  $("region-note").hidden = !data.regions_truncated;
  $("region-note").textContent =
    "В списке 50 крупнейших областей. В маске сохранены все.";
}
function renderAttribution(data) {
  const s = N.summary(data);
  $("result-title").textContent = s.title;
  $("verdict-badge").textContent = "Результат проверки";
  $("verdict-badge").classList.toggle("clean", !s.positive);
  $("edit-source").textContent = s.attribution;
  $("attribution-note").textContent = s.note;
  $("attribution-note").hidden = !s.note;
  $("probability-details").hidden = !s.probabilities;
  const list = $("class-probabilities");
  list.replaceChildren();
  if (s.probabilities)
    N.classes.forEach((label) => {
      const row = document.createElement("div"),
        term = document.createElement("dt"),
        value = document.createElement("dd");
      const meter = document.createElement("div"),
        fill = document.createElement("span");
      term.textContent = N.labels[label];
      value.textContent = N.percent(s.probabilities[label]);
      meter.className = "probability-meter";
      meter.setAttribute("aria-hidden", "true");
      fill.style.width = s.probabilities[label] * 100 + "%";
      meter.append(fill);
      row.append(term, value, meter);
      list.append(row);
    });
}
function renderResult(data) {
  window.NonSlopVisualDescription?.setResult(data, file);
  renderAttribution(data);
  const explanation = data.explanation;
  const hasExplanation =
    explanation?.version === 1 && typeof explanation.summary === "string";
  $("explanation-panel").hidden = !hasExplanation;
  $("explanation-summary").textContent = hasExplanation
    ? explanation.summary
    : "";
  regionButtons(data);
  $("area-value").textContent = N.percent(data.area_fraction);
  $("region-count").textContent = Number.isInteger(data.region_count)
    ? data.region_count.toLocaleString("ru-RU")
    : "—";
  $("focus-findings").disabled = !N.validBox(
    data.findings_bounds,
    data.width,
    data.height,
  );
  $("download-mask").href = "data:image/png;base64," + data.mask_base64;
  $("download-mask").download =
    file.name.replace(/\.[^.]+$/, "") + "-nonslop-mask.png";
  $("results").hidden = false;
  $("result-placeholder").hidden = true;
  $("display-options").hidden = false;
  $("dimensions").textContent = data.width + " × " + data.height + " px";
  setView("overlay");
}
async function analyzeImage() {
  if (!file || busy || reading) return;
  showError();
  resetResult();
  busy = true;
  $("analyzing-label").textContent = "Загружаем изображение…";
  updateControls();
  viewer.mask =
    viewer.fill =
    viewer.edge =
    viewer.blackEdge =
    viewer.roi =
      null;
  viewer.draw();
  const token = generation,
    controller = new AbortController();
  pendingRequest = controller;
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 185000);
  try {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    if (token !== generation || pendingRequest !== controller) return;
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(
        typeof payload.detail === "string"
          ? payload.detail
          : "Не удалось выполнить анализ. Повторите проверку.",
      );
    }
    const submitted = await response.json();
    let data = submitted;
    if (response.status === 202) {
      if (!submitted || !/^[a-f0-9]{32}$/.test(submitted.job_id))
        throw new Error("Сервис вернул некорректный номер проверки.");
      while (true) {
        if (
          token !== generation ||
          pendingRequest !== controller ||
          controller.signal.aborted
        )
          return;
        const status = await fetch(`/api/jobs/${submitted.job_id}`, {
          signal: controller.signal,
        });
        const job = await status.json();
        if (
          token !== generation ||
          pendingRequest !== controller ||
          controller.signal.aborted
        )
          return;
        if (!status.ok)
          throw new Error(
            typeof job?.detail === "string"
              ? job.detail
              : "Не удалось получить статус проверки.",
          );
        if (job?.status === "error")
          throw new Error(
            typeof job.error === "string"
              ? job.error
              : "Не удалось выполнить проверку.",
          );
        if (job?.status === "done") {
          data = job.result;
          break;
        }
        if (job?.status === "pending") {
          $("analyzing-label").textContent =
            Number.isInteger(job.queue_position) && job.queue_position > 0
              ? `Позиция в очереди: ${job.queue_position}`
              : "Ожидаем в очереди…";
        } else if (job?.status === "running") {
          $("analyzing-label").textContent = "Проверяем фотографию";
        } else throw new Error("Неизвестный статус проверки.");
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    }
    if (token !== generation || pendingRequest !== controller) return;
    if (
      !data ||
      typeof data.manipulated !== "boolean" ||
      !Number.isFinite(data.area_fraction) ||
      data.area_fraction < 0 ||
      data.area_fraction > 1 ||
      !Number.isFinite(data.inference_ms) ||
      !Number.isInteger(data.width) ||
      !Number.isInteger(data.height) ||
      data.width < 1 ||
      data.height < 1 ||
      data.width * data.height > MAX_PIXELS ||
      !data.mask_base64
    )
      throw new Error("Сервис вернул неполный результат.");
    const [mask, normalized] = await Promise.all([
      loadImage("data:image/png;base64," + data.mask_base64),
      data.original_base64
        ? loadImage("data:image/png;base64," + data.original_base64)
        : Promise.resolve(viewer.image),
    ]);
    if (token !== generation || pendingRequest !== controller) return;
    if (
      normalized.naturalWidth !== data.width ||
      normalized.naturalHeight !== data.height
    )
      throw new Error("Размер изображения и результата не совпадает.");
    viewer.setImage(normalized);
    viewer.setMask(mask, data.roi);
    result = data;
    completedAt = new Date();
    renderResult(data);
  } catch (error) {
    if (
      token === generation &&
      pendingRequest === controller &&
      (!controller.signal.aborted || timedOut)
    ) {
      showError(
        timedOut
          ? "Проверка заняла слишком много времени. Повторите её."
          : error instanceof TypeError
            ? "Нет соединения с сервисом. Попробуйте ещё раз."
            : error.message,
      );
    }
  } finally {
    clearTimeout(timer);
    if (token === generation && pendingRequest === controller) {
      pendingRequest = null;
      busy = false;
      updateControls();
    }
  }
}
async function downloadReport() {
  if (!result || busy) return;
  const reportGeneration = generation;
  const reportName = file.name;
  const button = $("download-report");
  button.disabled = true;
  try {
    const pdf = await window.NonSlopPDF.create(
      result,
      reportName,
      viewer.exportImage(false),
      viewer.exportImage(true),
      completedAt.toLocaleString("ru-RU"),
      (result.regions || []).slice(0, 12).map((region, index) => ({
        index,
        original: viewer.regionPreview(region, false, 768),
        overlay: viewer.regionPreview(region, true, 768),
      })),
    );
    if (reportGeneration !== generation) return;
    const url = URL.createObjectURL(pdf);
    const link = document.createElement("a");
    link.href = url;
    link.download = reportName.replace(/\.[^.]+$/, "") + "-non-slop-report.pdf";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch {
    showError(
      "Не удалось подготовить отчёт. PNG-маску можно скачать отдельно.",
    );
  } finally {
    button.disabled = !result || busy;
  }
}
let closingAbout = false;
async function closeAbout() {
  const dialog = $("about-dialog");
  if (!dialog.open || closingAbout) return;
  closingAbout = true;
  const animations = dialog.getAnimations({ subtree: true });
  animations.forEach((animation) => animation.reverse());
  await Promise.allSettled(animations.map((animation) => animation.finished));
  dialog.close();
  closingAbout = false;
}
$("about-project").addEventListener("click", () =>
  $("about-dialog").showModal(),
);
$("close-about").addEventListener("click", closeAbout);
$("about-dialog").addEventListener("cancel", (event) => {
  event.preventDefault();
  closeAbout();
});
fetch("/api/config")
  .then((response) => (response.ok ? response.json() : null))
  .then((config) => {
    const url = config?.telegram_url;
    if (
      typeof url === "string" &&
      /^https:\/\/t\.me\/[A-Za-z0-9_]{5,32}$/.test(url)
    ) {
      $("telegram-bot").href = url;
      $("telegram-bot").hidden = false;
    }
  })
  .catch(() => {});
$("choose-file").addEventListener("click", () => input.click());
$("clear-file").addEventListener("click", clearFile);
$("retry").addEventListener("click", analyzeImage);
input.addEventListener("change", () => {
  selectFile(input.files[0]);
  input.value = "";
});
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy && !reading) dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", (event) => {
  if (!dropzone.contains(event.relatedTarget))
    dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  if (busy || reading) return;
  if (event.dataTransfer.files.length !== 1)
    return showError("Выберите одно изображение.");
  selectFile(event.dataTransfer.files[0]);
});
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
document
  .querySelectorAll("[data-view]")
  .forEach((button) =>
    button.addEventListener("click", () => setView(button.dataset.view)),
  );
$("zoom-in").addEventListener("click", () => viewer.zoom(1.25));
$("zoom-out").addEventListener("click", () => viewer.zoom(0.8));
$("fit-image").addEventListener("click", () => viewer.fit());
$("focus-findings").addEventListener("click", () => {
  if (result) {
    activeRegion = hoverRegion = -1;
    setView("overlay");
    viewer.focus(result.findings_bounds);
  }
});
$("roi-legend").addEventListener("click", () => {
  viewer.showROI = !viewer.showROI;
  setView(viewer.view);
});
$("mask-color").addEventListener("change", () => {
  viewer.color = $("mask-color").value;
  document.documentElement.style.setProperty("--mask", viewer.color);
  viewer.tint();
  viewer.draw();
});
$("mask-style").addEventListener("change", () => {
  viewer.style = $("mask-style").value;
  viewer.draw();
});
$("mask-opacity").addEventListener("input", () => {
  viewer.opacity = Number($("mask-opacity").value) / 100;
  $("opacity-value").textContent = $("mask-opacity").value + "%";
  viewer.draw();
});
$("download-report").addEventListener("click", downloadReport);
$("show-numbers").addEventListener("change", () => updateRegionMarkers());
const holdButton = $("hold-original");
holdButton.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  event.preventDefault();
  holdButton.setPointerCapture?.(event.pointerId);
  startCompare();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture", "blur"])
  holdButton.addEventListener(name, stopCompare);
holdButton.addEventListener("keydown", (event) => {
  if ([" ", "Enter"].includes(event.key)) {
    event.preventDefault();
    startCompare();
  }
});
holdButton.addEventListener("keyup", (event) => {
  if ([" ", "Enter"].includes(event.key)) {
    event.preventDefault();
    stopCompare();
  }
});
window.addEventListener("blur", stopCompare);
document.addEventListener?.("visibilitychange", () => {
  if (document.hidden) stopCompare();
});
$("copy-result").addEventListener("click", async () => {
  if (!result || busy) return;
  const text = N.resultText(result),
    token = generation;
  try {
    await navigator.clipboard.writeText(text);
    if (token === generation) $("copy-status").textContent = "Скопировано";
  } catch {
    if (token !== generation) return;
    const fallback = $("copy-fallback");
    fallback.hidden = false;
    fallback.value = text;
    fallback.focus();
    fallback.select();
    $("copy-status").textContent = "Скопируйте выделенный текст.";
  }
});
document.querySelectorAll("[data-example]").forEach((button) =>
  button.addEventListener("click", async () => {
    if (busy || reading) return;
    showError();
    reading = true;
    updateControls();
    try {
      const response = await fetch("/examples/" + button.dataset.example);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      reading = false;
      await selectFile(
        new File([blob], button.dataset.example, { type: "image/jpeg" }),
      );
    } catch {
      showError("Не удалось открыть пример. Загрузите свою фотографию.");
    } finally {
      reading = false;
      updateControls();
    }
  }),
);
updateControls();
