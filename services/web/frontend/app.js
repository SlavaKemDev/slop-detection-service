"use strict";

const $ = (id) => document.getElementById(id);
const input = $("file-input");
const dropzone = $("dropzone");
const original = $("original-image");
const resultImage = $("result-image");
const viewButtons = document.querySelectorAll("[data-view]");
const probabilityInfo = $("probability-info");
const probabilityToggle = $("probability-toggle");
let file = null;
let result = null;
let busy = false;
let reading = false;
let originalURL = null;
let pendingRequest = null;
let currentView = "original";

function setProbabilityTooltip(open) {
  open = open && !probabilityInfo.hidden;
  $("probability-tooltip").hidden = !open;
  probabilityToggle.setAttribute("aria-expanded", String(open));
}

probabilityInfo.addEventListener("pointerenter", () => setProbabilityTooltip(true));
probabilityInfo.addEventListener("pointerleave", () => {
  if (document.activeElement !== probabilityToggle) setProbabilityTooltip(false);
});
probabilityToggle.addEventListener("focus", () => setProbabilityTooltip(true));
probabilityToggle.addEventListener("blur", () => setProbabilityTooltip(false));
probabilityToggle.addEventListener("click", () => setProbabilityTooltip(true));
window.addEventListener("pointerdown", (event) => {
  if (!probabilityInfo.contains(event.target)) setProbabilityTooltip(false);
});
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setProbabilityTooltip(false);
});

function updateROI() {
  const frame = $("roi-frame"), caption = $("roi-caption");
  frame.hidden = caption.hidden = true;
  if (!result || busy || reading || currentView === "mask" || !$("error-message").hidden) return;
  const { roi, width, height } = result;
  if (!roi || ![width, height, roi.x, roi.y, roi.width, roi.height].every(Number.isInteger)
      || width < 1 || height < 1 || roi.x < 0 || roi.y < 0 || roi.width < 1 || roi.height < 1
      || roi.x + roi.width > width || roi.y + roi.height > height) return;
  const image = currentView === "original" ? original : resultImage;
  if (!image.complete || image.naturalWidth !== width || image.naturalHeight !== height) return;
  const bounds = image.getBoundingClientRect(), stage = $("image-stage").getBoundingClientRect();
  if (bounds.width <= 0 || bounds.height <= 0) return;
  frame.style.left = `${bounds.left - stage.left + roi.x * bounds.width / width}px`;
  frame.style.top = `${bounds.top - stage.top + roi.y * bounds.height / height}px`;
  frame.style.width = `${roi.width * bounds.width / width}px`;
  frame.style.height = `${roi.height * bounds.height / height}px`;
  frame.hidden = caption.hidden = false;
}

original.addEventListener("load", updateROI);
resultImage.addEventListener("load", updateROI);
window.addEventListener("resize", updateROI);
if (typeof ResizeObserver === "function") {
  const observer = new ResizeObserver(updateROI);
  [original, resultImage, $("image-stage")].forEach((element) => observer.observe(element));
}

function showError(message = "") {
  $("error-message").textContent = message;
  $("error-message").hidden = !message;
  updateROI();
}

function updateButtons() {
  input.disabled = busy || reading;
  $("choose-file").disabled = busy || reading;
  $("clear-file").disabled = reading;
  viewButtons.forEach((button) => { button.disabled = busy; });
  updateROI();
}

function setView(view) {
  if (view !== "original" && !result) return;
  currentView = view;
  original.hidden = view !== "original";
  resultImage.hidden = view === "original";
  $("image-stage").classList.toggle("mask-view", view === "mask");
  if (view !== "original") {
    resultImage.src = `data:image/png;base64,${view === "mask" ? result.mask_base64 : result.overlay_base64}`;
    resultImage.alt = view === "mask" ? "Бинарная маска: белым отмечены предполагаемые ИИ-изменения" : "Предполагаемые ИИ-изменения выделены цветом";
  }
  viewButtons.forEach((button) => {
    const active = button.dataset.view === view;
    button.classList.toggle("selected", active);
    button.setAttribute("aria-pressed", String(active));
  });
  updateROI();
}

async function selectFile(candidate) {
  if (!candidate || busy || reading) return;
  showError();
  if (!/^image\/(jpeg|png|webp)$/.test(candidate.type)) return showError("Выберите JPG, PNG или WebP.");
  if (candidate.size > 20 * 1024 * 1024) return showError("Размер файла превышает 20 МБ.");
  reading = true;
  updateButtons();
  const previewURL = URL.createObjectURL(candidate);
  try {
    const preview = new Image();
    preview.src = previewURL;
    await preview.decode();
    if (originalURL) URL.revokeObjectURL(originalURL);
    originalURL = previewURL;
    original.src = previewURL;
    file = candidate;
    result = null;
    $("empty-state").hidden = true;
    dropzone.classList.add("has-image");
    $("results").hidden = true;
    $("toolbar").hidden = false;
    $("dimensions").textContent = `${preview.naturalWidth} × ${preview.naturalHeight} px`;
    $("file-name").textContent = candidate.name;
    setView("original");
  } catch {
    URL.revokeObjectURL(previewURL);
    showError("Не удалось прочитать изображение. Выберите другой файл.");
    return;
  } finally {
    reading = false;
    updateButtons();
  }
  await analyzeImage();
}

$("choose-file").addEventListener("click", () => input.click());
$("clear-file").addEventListener("click", () => {
  pendingRequest?.abort();
  pendingRequest = null;
  file = null;
  result = null;
  busy = false;
  input.value = "";
  if (originalURL) URL.revokeObjectURL(originalURL);
  originalURL = null;
  original.removeAttribute("src");
  resultImage.removeAttribute("src");
  $("download-mask").removeAttribute("href");
  setView("original");
  original.hidden = true;
  $("toolbar").hidden = true;
  $("results").hidden = true;
  setProbabilityTooltip(false);
  $("analyzing-state").hidden = true;
  $("empty-state").hidden = false;
  $("image-stage").setAttribute("aria-busy", "false");
  dropzone.classList.remove("has-image", "dragging");
  showError();
  updateButtons();
});
input.addEventListener("change", () => { selectFile(input.files[0]); input.value = ""; });
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy && !reading) dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", (event) => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  if (busy || reading) return;
  if (event.dataTransfer.files.length !== 1) return showError("Выберите одно изображение.");
  selectFile(event.dataTransfer.files[0]);
});
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
viewButtons.forEach((button) => button.addEventListener("click", () => setView(button.dataset.view)));

async function analyzeImage() {
  if (!file || busy || reading) return;
  showError();
  result = null;
  busy = true;
  const controller = new AbortController();
  pendingRequest = controller;
  $("results").hidden = true;
  setProbabilityTooltip(false);
  $("analyzing-label").textContent = "Загружаем изображение...";
  $("analyzing-state").hidden = false;
  $("image-stage").setAttribute("aria-busy", "true");
  setView("original");
  updateButtons();
  const form = new FormData();
  form.append("file", file);
  try {
    const response = await fetch("/api/analyze", { method: "POST", body: form, signal: controller.signal });
    if (controller.signal.aborted || pendingRequest !== controller) return;
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === "string" ? error.detail : "Не удалось выполнить анализ. Загрузите файл ещё раз.");
    }
    const submission = await response.json().catch(() => ({}));
    if (controller.signal.aborted || pendingRequest !== controller) return;
    if (!submission || typeof submission.job_id !== "string" || !submission.job_id) throw new Error("Не удалось создать проверку. Загрузите файл ещё раз.");
    let data;
    while (!controller.signal.aborted && pendingRequest === controller) {
      const statusResponse = await fetch(`/api/jobs/${encodeURIComponent(submission.job_id)}`, { signal: controller.signal });
      if (controller.signal.aborted || pendingRequest !== controller) return;
      const job = await statusResponse.json().catch(() => ({}));
      if (controller.signal.aborted || pendingRequest !== controller) return;
      if (!statusResponse.ok) throw new Error(typeof job?.detail === "string" ? job.detail : "Не удалось получить статус проверки. Загрузите файл ещё раз.");
      if (job?.status === "error") throw new Error(typeof job.error === "string" ? job.error : "Не удалось выполнить анализ. Загрузите файл ещё раз.");
      if (job?.status === "done") {
        data = job.result;
        break;
      }
      if (job?.status === "pending") {
        $("analyzing-label").textContent = Number.isInteger(job.queue_position) && job.queue_position > 0
          ? `Позиция в очереди: ${job.queue_position}` : "Ожидаем в очереди...";
      } else if (job?.status === "running") {
        $("analyzing-label").textContent = "Проверяем изображение...";
      } else {
        throw new Error("Не удалось получить статус проверки. Загрузите файл ещё раз.");
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    if (controller.signal.aborted || pendingRequest !== controller) return;
    if (!data || typeof data.manipulated !== "boolean" || !Number.isFinite(data.area_fraction) || data.area_fraction < 0 || data.area_fraction > 1 || !Number.isFinite(data.inference_ms) || !data.mask_base64 || !data.overlay_base64) throw new Error("Неполный результат. Загрузите файл ещё раз.");
    result = data;
    if (data.original_base64) original.src = `data:image/png;base64,${data.original_base64}`;
    $("result-title").textContent = data.manipulated ? "Найдены ИИ-изменения" : "ИИ-изменения не найдены";
    $("results").classList.toggle("clean", !data.manipulated);
    const editSource = data.edit_source?.label;
    var editSourceText = "";
    switch (editSource) {
      case "ps":
        editSourceText = "Вероятно, изображение было изменено в Photoshop или аналогичной программе";
        break;
      case "flux1dev":
        editSourceText = "Вероятно, изображение было сгенерировано с помощью ИИ-инструментов";
        break;
      case "flux1filldev":
        editSourceText = "Вероятно, исходное изображение было изменено с помощью ИИ-инструментов";
        break;
      case "non-ai":
        editSourceText = data.manipulated ? "Тип изменений определить не удалось" : "Вероятно, изображение не было изменено с помощью ИИ-инструментов";
        break;
      default:
        editSourceText = "Не удалось определить источник изменений";
    }
    $("edit-source").textContent = editSourceText;
    $("edit-source").hidden = !$("edit-source").textContent;
    const probabilities = data.edit_source?.probabilities;
    const classes = ["ps", "flux1dev", "flux1filldev", "non-ai"];
    const hasProbabilities = !data.edit_source?.empty_view
      && classes.every((label) => Number.isFinite(probabilities?.[label])
        && probabilities[label] >= 0 && probabilities[label] <= 1)
      && Math.abs(classes.reduce((sum, label) => sum + probabilities[label], 0) - 1) < 0.00001;
    $("class-probabilities").hidden = !hasProbabilities;
    $("probabilities-unavailable").hidden = data.edit_source?.empty_view !== true;
    probabilityInfo.hidden = !hasProbabilities && data.edit_source?.empty_view !== true;
    if (hasProbabilities) {
      classes.forEach((label) => {
        $("probability-" + label).textContent = `${(probabilities[label] * 100).toLocaleString("ru-RU", {
          minimumFractionDigits: 1, maximumFractionDigits: 1 })} %`;
      });
    }
    const percent = data.area_fraction * 100;
    $("area-value").textContent = percent > 0 && percent < 0.1 ? "< 0,1 %" : `${percent.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} %`;
    $("time-value").textContent = `· ${Math.round(data.inference_ms).toLocaleString("ru-RU")} мс`;
    $("download-mask").href = `data:image/png;base64,${data.mask_base64}`;
    $("download-mask").download = `${file.name.replace(/\.[^.]+$/, "")}-nonslop-mask.png`;
    $("dimensions").textContent = `${data.width} × ${data.height} px`;
    $("results").hidden = false;
    setView("overlay");
  } catch (error) {
    if (!controller.signal.aborted && pendingRequest === controller) showError(error instanceof TypeError ? "Нет соединения с сервисом. Загрузите изображение ещё раз." : error.message);
  } finally {
    if (!controller.signal.aborted && pendingRequest === controller) {
      pendingRequest = null;
      busy = false;
      $("analyzing-state").hidden = true;
      $("image-stage").setAttribute("aria-busy", "false");
      updateButtons();
    }
  }
}

