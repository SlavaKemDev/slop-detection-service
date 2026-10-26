/* Local-only PDF export. jsPDF and the Cyrillic font are vendored, not fetched from a CDN. */
(function (root) {
  "use strict";
  let assetsPromise;
  async function reportAssets() {
    if (!assetsPromise)
      assetsPromise = Promise.all(
        ["/vendor/DejaVuSans.ttf", "/robot-icon.png"].map(async (url) => {
          const response = await fetch(url);
          if (!response.ok) throw new Error("Report asset unavailable");
          const bytes = new Uint8Array(await response.arrayBuffer());
          let binary = "";
          for (let i = 0; i < bytes.length; i += 8192)
            binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
          return btoa(binary);
        }),
      ).catch((error) => {
        assetsPromise = null;
        throw error;
      });
    return assetsPromise;
  }
  async function create(data, filename, original, overlay, date, details = []) {
    const [font, robot] = await reportAssets();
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
      title: "Non Slop - результат проверки",
      subject: filename,
      creator: "Non Slop",
    });
    function text(value, x, y, size = 10, width = 174) {
      doc.setFontSize(size);
      const lines = doc.splitTextToSize(String(value), width);
      doc.text(lines, x, y, { lineHeightFactor: 1.3 });
      return y + lines.length * size * 0.46;
    }
    let overlayRect;
    const regionPages = new Map();
    function picture(image, title, x, top, width, height) {
      doc.setTextColor(82, 100, 120);
      text(title, x, top, 9, width);
      const scale = Math.min(width / data.width, height / data.height);
      const w = data.width * scale,
        h = data.height * scale;
      doc.addImage(
        image,
        "PNG",
        x + (width - w) / 2,
        top + 5,
        w,
        h,
        undefined,
        "FAST",
      );
      if (image === overlay && data.area_fraction > 0)
        overlayRect = {
          x: x + (width - w) / 2,
          y: top + 5,
          width: w,
          height: h,
          scale,
        };
      return top + 5 + h;
    }

    doc.addImage("data:image/png;base64," + robot, "PNG", 18, 14, 14, 14);
    doc.setTextColor(30, 41, 59);
    text("Non Slop", 36, 22, 18);
    doc.setTextColor(82, 100, 120);
    text("Отчет о проверке фотографии", 36, 29, 9);
    doc.setDrawColor(220, 228, 237);
    doc.line(18, 36, 192, 36);

    doc.setFontSize(9);
    const nameLines = doc.splitTextToSize("Файл: " + filename, 174);
    const shownName = nameLines.slice(0, 3);
    if (nameLines.length > 3) shownName[2] = shownName[2].slice(0, -3) + "...";
    doc.text(shownName, 18, 44, { lineHeightFactor: 1.3 });
    let y = text(
      "Дата проверки: " + date,
      18,
      44 + shownName.length * 9 * 0.46 + 2,
      9,
    );
    doc.setTextColor(30, 41, 59);
    y = text(s.title, 18, y + 9, 16);
    if (s.positive)
      y = text(
        s.note
          ? "Способ изменения определить не удалось."
          : "Предполагаемый способ изменения: " + s.attribution,
        18,
        y + 3,
        10,
      );
    if (data.area_fraction > 0 && data.explanation?.version !== 1)
      y = text(
        "Выделено: " + N.percent(data.area_fraction) + " площади фотографии",
        18,
        y + 3,
        10,
      );

    const explanation = data.explanation;
    if (explanation?.version === 1) y = text(explanation.summary, 18, y + 4, 9);

    const top = y + 10;
    let bottom;
    if (data.area_fraction === 0) {
      bottom = picture(
        original,
        "Загруженное фото",
        18,
        top,
        174,
        250 - top - 5,
      );
    } else if (data.width / data.height > 1.4) {
      const height = (250 - top - 23) / 2;
      bottom = picture(original, "Загруженное фото", 18, top, 174, height);
      bottom = picture(
        overlay,
        "Маска изменений",
        18,
        bottom + 13,
        174,
        height,
      );
    } else {
      const height = 250 - top - 5;
      bottom = picture(original, "Загруженное фото", 18, top, 82, height);
      picture(overlay, "Маска изменений", 110, top, 82, height);
    }
    if (data.area_fraction > 0)
      text("Цветом выделены найденные области.", 18, bottom + 8, 8.5);
    doc.setDrawColor(220, 228, 237);
    doc.line(18, 274, 192, 274);
    text("Non Slop · Поиск ИИ-правок", 18, 281, 8.5);
    const validDetails = (Array.isArray(details) ? details : [])
      .slice(0, 12)
      .filter(
        (item) =>
          Number.isInteger(item.index) &&
          data.regions?.[item.index] &&
          item.original &&
          item.overlay,
      );
    for (const item of validDetails) {
      doc.addPage();
      const page = doc.getNumberOfPages();
      regionPages.set(item.index, page);
      doc.setTextColor(30, 41, 59);
      text("Область " + (item.index + 1), 18, 22, 17);
      const description = explanation?.regions?.find(
        (region) => region.index === item.index,
      );
      if (description) text(description.text, 18, 34, 10);
      text("Без маски", 18, 54, 10);
      text("С маской", 110, 54, 10);
      doc.addImage(item.original, "PNG", 18, 61, 82, 61.5, undefined, "FAST");
      doc.addImage(item.overlay, "PNG", 110, 61, 82, 61.5, undefined, "FAST");
      doc.setTextColor(40, 77, 98);
      text("К общему изображению", 18, 142, 11);
      doc.link(18, 136, 80, 10, { pageNumber: 1 });
    }
    const remaining = (explanation?.regions || []).filter(
      (region) => !regionPages.has(region.index),
    );
    if (explanation?.version === 1 && remaining.length > 0) {
      let nextY;
      const nextPage = () => {
        doc.addPage();
        doc.setTextColor(30, 41, 59);
        text("Найденные области", 18, 22, 16);
        nextY = 36;
      };
      const flow = (value) => {
        doc.setFontSize(10);
        for (const line of doc.splitTextToSize(value, 174)) {
          if (nextY > 260) nextPage();
          doc.setFontSize(10);
          doc.text(line, 18, nextY);
          nextY += 4.6;
        }
        nextY += 4;
      };
      nextPage();
      if (validDetails.length)
        flow(
          "Увеличенные фрагменты приведены для первых 12 областей. Остальные находки:",
        );
      for (const region of remaining) {
        if (nextY > 245) nextPage();
        regionPages.set(region.index, doc.getNumberOfPages());
        flow(region.text);
      }
      if (explanation.total_count > explanation.listed_count)
        flow(
          `В списке ${explanation.listed_count} крупнейших областей из ${explanation.total_count}.`,
        );
      text("К общему изображению", 18, 275, 10);
      doc.link(18, 269, 80, 10, { pageNumber: 1 });
    }
    if (overlayRect && data.regions?.length) {
      doc.setPage(1);
      const points = N.markerLayout(
        data.regions,
        {
          ...overlayRect,
          iw: data.width,
          ih: data.height,
          width: 210,
          height: 297,
        },
        3.2,
      );
      for (const point of points) {
        if (!point.visible) continue;
        doc.setDrawColor(255, 255, 255);
        doc.setLineWidth(0.5);
        doc.line(point.anchorX, point.anchorY, point.x, point.y);
        doc.setFillColor(30, 41, 59);
        doc.circle(point.x, point.y, 3.2, "FD");
        doc.setTextColor(255, 255, 255);
        doc.setFontSize(8);
        doc.text(String(point.index + 1), point.x, point.y + 1, {
          align: "center",
        });
        if (regionPages.has(point.index))
          doc.link(point.x - 3.5, point.y - 3.5, 7, 7, {
            pageNumber: regionPages.get(point.index),
          });
      }
      doc.setTextColor(82, 100, 120);
      text("Нажмите на номер, чтобы открыть область крупнее.", 18, 266, 8);
    }
    const pageCount = doc.getNumberOfPages();
    for (let page = 1; page <= pageCount; page++) {
      doc.setPage(page);
      doc.setTextColor(82, 100, 120);
      text(`${page} / ${pageCount}`, 178, 291, 8, 20);
    }
    return doc.output("blob");
  }
  root.NonSlopPDF = { create };
})(window);
