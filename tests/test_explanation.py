import copy

import numpy as np
import pytest

from services.common.explanation import describe_mask, region_location, area_percent
from services.inference.app import mask_regions


def explain(mask):
    return describe_mask(mask_regions(mask), mask.shape[1], mask.shape[0], float(mask.mean()))


def test_empty_mask_is_not_proof_of_authenticity():
    report = explain(np.zeros((100, 100), dtype=bool))
    assert "не выделила" in report["summary"]
    assert "не подтверждение" in report["summary"]
    assert report["regions"] == []


@pytest.mark.parametrize("area", [0.00000001, 0.009999, 0.01, 0.010001, 1])
def test_explanation_does_not_confuse_empty_and_below_verdict_threshold(area):
    meta = {"region_count": 1, "regions": [dict(x=0, y=0, width=10, height=10, pixels=1)]}
    report = describe_mask(meta, 100, 100, area)
    assert ("ниже порога" in report["summary"]) is (area < 0.01)
    assert "не выделила" not in report["summary"]
    assert "добавили" in report["caveat"]  # limitation, not an inferred operation


@pytest.mark.parametrize("x,y,location", [
    (0, 0, "вверху слева"), (40, 40, "в центре кадра"),
    (80, 80, "внизу справа"), (0, 40, "в центральной левой части"),
])
def test_location_uses_normalized_bbox_not_object_names(x, y, location):
    assert region_location(dict(x=x,y=y,width=10,height=10),100,100) == location


def test_multiple_regions_and_truncated_list_keep_authoritative_totals():
    mask = np.zeros((100, 100), dtype=bool)
    mask[::3, ::3] = True
    saved = mask.copy()
    meta = mask_regions(mask)
    original_meta = copy.deepcopy(meta)
    report = describe_mask(meta,100,100,float(mask.mean()))
    assert report["total_count"] == 1156
    assert report["listed_count"] == len(report["regions"]) == 50
    assert "1156 областей" in report["summary"]
    assert "11,56%" in report["summary"]
    assert meta == original_meta
    np.testing.assert_array_equal(mask,saved)


def test_tiny_area_never_rounds_to_zero_or_up_to_threshold():
    assert area_percent(1/24000000) == "меньше 0,01%"
    assert area_percent(.0099999) == "меньше 1%"


def test_bot_renders_the_same_explanation_and_bounds_message_size():
    from services.bot.app import format_result
    mask = np.zeros((100,100),dtype=bool)
    mask[::3,::3] = True
    report = explain(mask)
    result = dict(manipulated=True,area_fraction=float(mask.mean()),explanation=report)
    message = format_result(result)
    assert report["summary"] in message
    for region in report["regions"][:3]:
        assert region["text"] in message
    assert report["regions"][3]["text"] not in message
    assert len(message) < 4096
