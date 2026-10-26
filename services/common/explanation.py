"""Deterministic descriptions of predictions, not semantic edit reconstruction.

This module adds no model calls and never changes masks or the overall verdict.
Regions are the detector's connected components, not necessarily distinct objects.
"""


def area_percent(fraction: float) -> str:
    if 0 < fraction < 0.0001:
        return "меньше 0,01%"
    if 0.00995 <= fraction < 0.01:
        return "меньше 1%"
    return f"{fraction * 100:.2f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def region_location(region: dict, width: int, height: int) -> str:
    """Location of the bounding-box centre in a fixed 3x3 image grid."""
    x = min(2, int(3 * (region["x"] + region["width"] / 2) / width))
    y = min(2, int(3 * (region["y"] + region["height"] / 2) / height))
    return (
        ("вверху слева", "вверху по центру", "вверху справа"),
        ("в центральной левой части", "в центре кадра", "в центральной правой части"),
        ("внизу слева", "внизу по центру", "внизу справа"),
    )[y][x]


def describe_mask(metadata: dict, width: int, height: int, area: float,
                  verdict_threshold: float = 0.01) -> dict:
    """Use authoritative total count/area, even when the region list is truncated."""
    count = metadata["region_count"]
    regions = metadata["regions"]
    descriptions = []
    for index, region in enumerate(regions):
        fraction = region["pixels"] / (width * height)
        location = region_location(region, width, height)
        descriptions.append({
            "index": index, "location": location, "area_fraction": fraction,
            "text": f"Область {index + 1}: {location} — {area_percent(fraction)} снимка.",
        })
    if area == 0:
        summary = "Подозрительных областей не найдено."
    else:
        word = "область" if count % 10 == 1 and count % 100 != 11 else (
            "области" if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14) else "областей")
        summary = f"Выделено: {count} {word}, {area_percent(area)} снимка."
        if descriptions:
            prefix = "Область" if count == 1 else "Самая крупная"
            summary += f" {prefix} {descriptions[0]['location']}."
        if area < verdict_threshold:
            summary += f" Площадь ниже порога {area_percent(verdict_threshold)}."
    return {
        "version": 1, "summary": summary, "regions": descriptions,
        "listed_count": len(descriptions), "total_count": count,
    }
