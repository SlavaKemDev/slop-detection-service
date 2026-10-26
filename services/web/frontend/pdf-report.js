/* Local-only PDF export. jsPDF and the Cyrillic font are vendored, not fetched from a CDN. */
(function (root) {
  "use strict";
  let fontPromise;
  async function fontData() {
    if (!fontPromise)
      fontPromise = fetch("/vendor/DejaVuSans.ttf")
        .then((response) => {
          if (!response.ok) throw new Error("Font unavailable");
          return response.arrayBuffer();
        })
        .then((buffer) => {
          const bytes = new Uint8Array(buffer);
          let binary = "";
          for (let i = 0; i < bytes.length; i += 8192)
            binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
          return btoa(binary);
        })
        .catch((error) => {
          fontPromise = null;
          throw error;
        });
    return fontPromise;
  }
  async function create(data, filename, original, overlay, date, settings) {
    const font = await fontData();
    const N = root.NonSlop,
      s = N.summary(data);
    const doc = new root.jspdf.jsPDF({
      unit: "mm",
      format: "a4",
      compress: true,
      putOnlyUsedFonts: true,
    });
    doc.addFileToVFS("DejaVuSans.ttf", font);
    doc.addFont("DejaVuSans.ttf", "DejaVu", "normal");
    doc.setFont("DejaVu");
    doc.setProperties({
      title: "NonSlop - результат проверки",
      subject: filename,
      creator: "NonSlop",
    });
    function text(value, x, y, size = 10, width = 174) {
      doc.setFontSize(size);
      const lines = doc.splitTextToSize(String(value), width);
      doc.text(lines, x, y);
      return y + lines.length * size * 0.42;
    }
    function heading(title, number) {
      doc.setTextColor(30, 41, 59);
      text("NonSlop / " + title, 18, 20, 17);
      doc.setDrawColor(220, 228, 237);
      doc.line(18, 25, 192, 25);
      doc.setTextColor(30, 41, 59);
    }
    function picture(image, title, top) {
      text(title, 18, top, 10);
      const scale = Math.min(174 / data.width, 78 / data.height);
      const w = data.width * scale,
        h = data.height * scale;
      doc.addImage(
        image,
        "PNG",
        (210 - w) / 2,
        top + 5,
        w,
        h,
        undefined,
        "FAST",
      );
    }
    heading("Проверка фотографии", 1);
    let y = text(s.title, 18, 35, 13);
    y = text("Файл: " + filename.slice(0, 180), 18, y + 3, 9);
    text(
      "Дата: " + date + "  |  Выделено: " + N.percent(data.area_fraction),
      18,
      y + 2,
      9,
    );
    picture(original, "Исходная фотография", 77);
    picture(overlay, "Предполагаемые изменения (без рамки ROI)", 173);
    doc.addPage();
    heading("Подробности проверки", 2);
    y = text("Предполагаемый источник генерации", 18, 36, 12);
    y = text(s.attribution, 18, y + 3, 10);
    y = text(s.note, 18, y + 3, 9);
    if (s.probabilities) {
      for (const label of N.classes)
        y = text(
          N.labels[label] + ": " + N.percent(s.probabilities[label]),
          18,
          y + 3,
          9,
        );
    }
    y = text(
      "Оценки классификатора не являются вероятностью подлинности всей фотографии.",
      18,
      y + 5,
      9,
    );
    y = text("Параметры проверки", 18, y + 8, 12);
    const fields = [
      ["Модель", data.model],
      ["Классификатор", data.edit_source_model || "недоступен"],
      ["Размер", data.width + " x " + data.height + " px"],
      ["Областей", data.region_count],
      ["Устройство", data.device],
      ["Время модели", Math.round(data.inference_ms) + " мс"],
      ["ROI", data.roi ? JSON.stringify(data.roi) : "нет"],
      [
        "Отображение",
        settings.mask_color +
          ", " +
          settings.style +
          ", заливка " +
          Math.round(settings.opacity * 100) +
          "%",
      ],
    ];
    for (const [key, value] of fields)
      y = text(key + ": " + value, 18, y + 2, 9);
    y = text("SHA256 весов сегментации", 18, y + 7, 10);
    for (const [key, value] of Object.entries(data.checkpoint_sha256 || {}))
      y = text(key + ": " + value, 18, y + 2, 7.5);
    text(
      "Сформировано локально в браузере. Цвет и обводка не изменяют бинарную маску; PNG-маска скачивается отдельно.",
      18,
      263,
      8,
    );
    const explanation = data.explanation;
    if (explanation?.version === 1) {
      let nextY;
      const newExplanationPage = () => {
        doc.addPage();
        heading("Объяснение находок");
        nextY = 36;
      };
      const flow = (value, size = 10) => {
        doc.setFontSize(size);
        for (const line of doc.splitTextToSize(String(value), 174)) {
          if (nextY + size * 0.46 > 260) newExplanationPage();
          doc.setFontSize(size);
          doc.text(line, 18, nextY);
          nextY += size * 0.46;
        }
        nextY += 4;
      };
      newExplanationPage();
      flow(explanation.summary, 12);
      flow(explanation.caveat, 9);
      flow(explanation.location_method, 9);
      for (const region of explanation.regions || []) flow(region.text);
      if (explanation.total_count > explanation.listed_count)
        flow(
          `Описаны ${explanation.listed_count} крупнейших областей из ${explanation.total_count}. Полная маска сохраняет все выделения.`,
          9,
        );
    }
    const pages = doc.getNumberOfPages();
    for (let page = 1; page <= pages; page++) {
      doc.setPage(page);
      doc.setTextColor(82, 100, 120);
      text("Прогноз модели; порог площади изменений - 1%", 18, 283, 8);
      text(page + " / " + pages, 178, 283, 8, 20);
    }
    return doc.output("blob");
  }
  root.NonSlopPDF = { create };
})(window);
