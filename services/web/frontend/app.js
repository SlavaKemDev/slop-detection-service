"use strict";

const $ = (id) => document.getElementById(id);
const input = $("file-input");
const dropzone = $("dropzone");
const original = $("original-image");
const resultImage = $("result-image");
const viewButtons = document.querySelectorAll("[data-view]");
const modeButtons = document.querySelectorAll("[data-mode]");
const modeStorageKey = "sloptrace-mode";
let mode = "normal";
try {
  if (localStorage.getItem(modeStorageKey) === "advanced") mode = "advanced";
} catch {}
let file = null;
let result = null;
let busy = false;
let reading = false;
let originalURL = null;
let pendingRequest = null;

function showError(message = "") {
  $("error-message").textContent = message;
  $("error-message").hidden = !message;
}

function updateButtons() {
  input.disabled = busy || reading;
  $("choose-file").disabled = busy || reading;
  $("clear-file").disabled = reading;
  viewButtons.forEach((button) => { button.disabled = busy; });
  modeButtons.forEach((button) => { button.disabled = busy || reading; });
}

function updateModeButtons() {
  modeButtons.forEach((button) => {
    const active = button.dataset.mode === mode;
    button.classList.toggle("selected", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

function showProgress(data) {
  if (!Number.isInteger(data.completed) || !Number.isInteger(data.total) || data.total < 1 || data.completed < 0 || data.completed > data.total) throw new Error("Не удалось прочитать прогресс анализа. Загрузите файл ещё раз.");
  const percent = Math.floor(data.completed * 100 / data.total);
  $("progress-percent").hidden = false;
  $("progress-percent").textContent = `${percent} %`;
  $("tile-progress").hidden = false;
  $("progress-bar").setAttribute("aria-valuenow", String(percent));
  $("progress-fill").style.width = `${percent}%`;
  $("progress-detail").textContent = `${data.completed} из ${data.total} фрагментов`;
  $("analyzing-label").textContent = percent === 100 ? "Готовим результат…" : "Изучаем детали изображения…";
}

async function readAdvancedResponse(response, controller) {
  const reader = response.body?.getReader();
  if (!reader) throw new Error("Браузер не поддерживает отображение прогресса. Обновите браузер.");
  const decoder = new TextDecoder();
  let buffer = "";
  function readEvent(line) {
    let event;
    try { event = JSON.parse(line); }
    catch { throw new Error("Не удалось прочитать ответ сервиса. Загрузите файл ещё раз."); }
    if (event?.type === "progress") showProgress(event);
    else if (event?.type === "result") return event;
    else if (event?.type === "error") throw new Error(typeof event.detail === "string" ? event.detail : "Не удалось выполнить анализ. Загрузите файл ещё раз.");
    else throw new Error("Не удалось прочитать ответ сервиса. Загрузите файл ещё раз.");
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (controller.signal.aborted || pendingRequest !== controller) return null;
      buffer += decoder.decode(value, { stream: !done });
      let newline;
      while ((newline = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (!line) continue;
        const event = readEvent(line);
        if (event) return event.result;
      }
      if (done) {
        if (buffer.trim()) {
          const event = readEvent(buffer.trim());
          if (event) return event.result;
        }
        throw new Error("Сервис завершил обработку без результата. Загрузите файл ещё раз.");
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function setView(view) {
  if (view !== "original" && !result) return;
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
modeButtons.forEach((button) => button.addEventListener("click", () => {
  if (busy || reading || mode === button.dataset.mode) return;
  mode = button.dataset.mode;
  try { localStorage.setItem(modeStorageKey, mode); } catch {}
  updateModeButtons();
  if (file) analyzeImage();
}));
updateModeButtons();

async function analyzeImage() {
  if (!file || busy || reading) return;
  showError();
  result = null;
  busy = true;
  const controller = new AbortController();
  pendingRequest = controller;
  $("results").hidden = true;
  $("analysis-kicker").textContent = mode === "advanced" ? "Подробный анализ" : "Анализ изображения";
  $("analyzing-label").textContent = mode === "advanced" ? "Загружаем изображение…" : "Проверяем изображение…";
  $("progress-percent").hidden = true;
  $("tile-progress").hidden = true;
  $("progress-fill").style.width = "0%";
  $("progress-bar").setAttribute("aria-valuenow", "0");
  $("analyzing-state").hidden = false;
  $("image-stage").setAttribute("aria-busy", "true");
  setView("original");
  updateButtons();
  const form = new FormData();
  form.append("file", file);
  try {
    const response = await fetch(mode === "advanced" ? "/api/analyze?mode=advanced" : "/api/analyze", { method: "POST", body: form, signal: controller.signal });
    if (controller.signal.aborted || pendingRequest !== controller) return;
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(typeof error.detail === "string" ? error.detail : "Не удалось выполнить анализ. Загрузите файл ещё раз.");
    }
    const data = mode === "advanced" ? await readAdvancedResponse(response, controller) : await response.json().catch(() => ({}));
    if (controller.signal.aborted || pendingRequest !== controller) return;
    if (!data || typeof data.manipulated !== "boolean" || !Number.isFinite(data.area_fraction) || data.area_fraction < 0 || data.area_fraction > 1 || !Number.isFinite(data.inference_ms) || !data.mask_base64 || !data.overlay_base64) throw new Error("Неполный результат. Загрузите файл ещё раз.");
    result = data;
    if (data.original_base64) original.src = `data:image/png;base64,${data.original_base64}`;
    $("result-title").textContent = data.manipulated ? "Найдены ИИ-изменения" : "ИИ-изменения не найдены";
    $("results").classList.toggle("clean", !data.manipulated);
    const percent = data.area_fraction * 100;
    $("area-value").textContent = percent > 0 && percent < 0.1 ? "< 0,1 %" : `${percent.toLocaleString("ru-RU", { maximumFractionDigits: 1 })} %`;
    $("time-value").textContent = `· ${Math.round(data.inference_ms).toLocaleString("ru-RU")} мс`;
    $("download-mask").href = `data:image/png;base64,${data.mask_base64}`;
    $("download-mask").download = `${file.name.replace(/\.[^.]+$/, "")}-sloptrace-mask.png`;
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

