/* Optional, user-triggered description. Credentials stay in the API process. */
(function () {
  "use strict";
  const panel = document.createElement("section");
  panel.className = "visual-description";
  panel.hidden = true;
  panel.setAttribute("aria-label", "Содержимое выделенных областей");
  const heading = document.createElement("h3");
  heading.textContent = "Что изменили";
  const hint = document.createElement("p");
  hint.className = "visual-description-hint";
  hint.textContent =
    "Фото и маска будут отправлены DeepSeek. До 4 крупнейших областей.";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary-button";
  button.textContent = "Описать области";
  const status = document.createElement("p");
  status.setAttribute("role", "status");
  const content = document.createElement("div");
  panel.append(heading, hint, button, status, content);
  document.getElementById("explanation-panel").after(panel);
  let enabled = false,
    current = null,
    token = 0,
    controller = null;

  function reset() {
    token++;
    controller?.abort();
    controller = null;
    current = null;
    panel.hidden = true;
    content.replaceChildren();
    status.textContent = "";
    button.disabled = false;
    button.hidden = false;
    hint.hidden = false;
    button.textContent = "Описать области";
  }
  function setResult(data, file) {
    reset();
    if (!file || !data?.regions?.length || !(data.area_fraction > 0)) return;
    current = { data, file };
    panel.hidden = !enabled;
  }
  button.addEventListener("click", async () => {
    if (!current || button.disabled) return;
    const requestToken = token;
    const request = current;
    controller = new AbortController();
    const requestController = controller;
    const signal = requestController.signal;
    const timer = setTimeout(() => requestController.abort(), 75000);
    button.disabled = true;
    status.textContent = "Рассматриваем выделенные области…";
    try {
      const bytes = Uint8Array.from(atob(request.data.mask_base64), (c) =>
        c.charCodeAt(0),
      );
      const form = new FormData();
      form.append("image", request.file, "image");
      form.append("mask", new Blob([bytes], { type: "image/png" }), "mask.png");
      form.append("regions", JSON.stringify(request.data.regions));
      const response = await fetch("/api/describe", {
        method: "POST",
        body: form,
        signal,
      });
      const result = await response.json();
      if (requestToken !== token) return;
      if (!response.ok)
        throw new Error(
          typeof result.detail === "string"
            ? result.detail
            : "Не удалось получить описание.",
        );
      if (!Array.isArray(result.regions) || typeof result.summary !== "string")
        throw new Error("Получено неполное описание.");
      const summary = document.createElement("p");
      summary.textContent = result.summary;
      content.replaceChildren(summary);
      for (const region of result.regions) {
        const row = document.createElement("p");
        const label = document.createElement("strong");
        label.textContent = `${region.index + 1}. ${region.subject}`;
        row.append(label);
        content.append(row);
      }
      status.textContent = "Описание DeepSeek";
      hint.hidden = true;
      button.hidden = true;
    } catch (error) {
      if (requestToken !== token) return;
      status.textContent = signal.aborted
        ? "Описание не получено вовремя. Попробуйте ещё раз."
        : error.message;
      button.disabled = false;
      button.textContent = "Повторить описание";
    } finally {
      clearTimeout(timer);
      if (requestToken === token) controller = null;
    }
  });
  fetch("/api/describe/config")
    .then((response) => (response.ok ? response.json() : {}))
    .then((config) => {
      enabled = config.enabled === true;
      panel.hidden = !enabled || !current;
    })
    .catch(() => {});
  window.NonSlopVisualDescription = { setResult, reset };
})();
