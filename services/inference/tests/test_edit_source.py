"""Check frozen detector pooling, masked RGB fusion and production labels."""

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from services.inference.edit_source import (ARCHITECTURE, BACKBONE, CLASSES, FEATURE_BLOCKS,
                                           FEATURE_DIM, MEAN, SIZE, STD, EditSourceClassifier,
                                           FeatureSegmenter, RoiEmbeddingClassifier,
                                           pool_features, roi_input)

B_SHA = "b" * 64


def feature_maps():
    generator = torch.Generator().manual_seed(42)
    return tuple(torch.randn(1, channels, side, side, generator=generator)
                 for channels, side in zip(FEATURE_BLOCKS, (2, 4, 8)))


class TinyRoi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(4, 1024)
        self.classifier = torch.nn.Linear(1024, len(CLASSES))

    def get_classifier(self):
        return self.classifier

    def reset_classifier(self, classes):
        assert classes == 0
        self.classifier = torch.nn.Identity()

    def forward(self, image):
        return self.projection(image.mean((2, 3)))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    import timm

    monkeypatch.setattr(timm, "create_model", lambda *args, **kwargs: TinyRoi())
    generator = torch.Generator().manual_seed(11)
    model = RoiEmbeddingClassifier(TinyRoi())
    with torch.no_grad():
        model.mean.copy_(torch.randn(FEATURE_DIM, generator=generator))
        model.std.copy_(torch.rand(FEATURE_DIM, generator=generator) + 0.5)
    saved = dict(classes=CLASSES, model=model.state_dict(),
                 args=dict(classes=list(CLASSES), architecture=ARCHITECTURE, view="roi", size=SIZE,
                           cache=dict(dimension=FEATURE_DIM, feature_blocks=list(FEATURE_BLOCKS),
                                      detector_sha256=B_SHA)))
    path = tmp_path / "best.pth"
    torch.save(saved, path)
    return path, saved


def test_pooling_matches_masked_block_means_in_training_order():
    maps = feature_maps()
    mask = torch.zeros(1, 1, 8, 8)
    mask[0, 0, :4, :4] = 1
    actual = pool_features(maps, mask)
    expected = torch.cat([maps[0][:, :, 0, 0], maps[1][:, :, :2, :2].mean((2, 3)),
                          maps[2][:, :, :4, :4].mean((2, 3))], dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert actual.shape == (1, FEATURE_DIM) and actual.dtype == torch.float32


def test_one_pixel_region_survives_on_the_coarsest_grid_and_half_features_pool_in_fp32():
    maps = tuple(value.half() for value in feature_maps())
    mask = torch.zeros(1, 1, 8, 8)
    mask[0, 0, 5, 6] = 1
    actual = pool_features(maps, mask)
    expected = torch.cat([maps[0][:, :, 1, 1], maps[1][:, :, 2, 3], maps[2][:, :, 5, 6]], dim=1).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32


def test_zero_mask_pooling_gives_zero_features():
    actual = pool_features(feature_maps(), torch.zeros(1, 1, 8, 8))
    assert actual.shape == (1, FEATURE_DIM) and not actual.any()


def test_native_rgb_is_normalized_then_masked_without_background_leakage():
    rgb = np.random.default_rng(7).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[70:90, 100:140] = 255
    actual = roi_input(rgb, mask)
    expected_rgb = ((rgb.astype(np.float32) / 255 - MEAN) / STD) * (mask > 0)[..., None]
    np.testing.assert_array_equal(actual[:3].permute(1, 2, 0).numpy(), expected_rgb)
    np.testing.assert_array_equal(actual[3].numpy(), (mask > 0).astype(np.float32))
    changed = rgb.copy()
    changed[mask == 0] = 255 - changed[mask == 0]
    torch.testing.assert_close(actual, roi_input(changed, mask), rtol=0, atol=0)
    assert actual.shape == (4, SIZE, SIZE) and actual.is_contiguous()


@pytest.mark.parametrize("rgb,mask", [(np.zeros((383, 384, 3), dtype=np.uint8), np.zeros((383, 384))),
                                      (np.zeros((384, 384, 3), dtype=np.float32), np.zeros((384, 384))),
                                      (np.zeros((384, 384, 3), dtype=np.uint8), np.zeros((384, 383)))])
def test_invalid_native_roi_is_rejected(rgb, mask):
    with pytest.raises(ValueError, match="ROI"):
        roi_input(rgb, mask)


def test_loaded_fusion_matches_rgb_then_zscored_b_concatenation_and_softmax(checkpoint):
    path, saved = checkpoint
    classifier = EditSourceClassifier(path, "cpu", B_SHA)
    maps = feature_maps()
    mask = torch.ones(1, 1, SIZE, SIZE)
    rgb = np.full((SIZE, SIZE, 3), 127, dtype=np.uint8)
    image = roi_input(rgb, mask[0, 0].numpy()).unsqueeze(0)
    embeddings = torch.cat([value.mean((2, 3)) for value in maps], dim=1)
    state = saved["model"]
    rgb_features = torch.nn.functional.linear(image.mean((2, 3)), state["roi.projection.weight"],
                                              state["roi.projection.bias"])
    combined = torch.cat((rgb_features, (embeddings - state["mean"]) / state["std"]), dim=1)
    expected = torch.nn.functional.linear(combined, state["classifier.weight"], state["classifier.bias"])
    torch.testing.assert_close(classifier.model(image, embeddings), expected, rtol=0, atol=0)
    probabilities = expected.softmax(1)[0]
    index = int(probabilities.argmax())
    result = classifier.predict(maps, mask, rgb)
    assert result == dict(class_id=index, label=CLASSES[index], empty_view=False,
                          confidence=pytest.approx(float(probabilities[index])),
                          probabilities=pytest.approx(dict(zip(CLASSES, probabilities.tolist()))))
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert result["confidence"] == result["probabilities"][result["label"]]
    assert not classifier.model.training


def test_pretrained_downloads_are_disabled(checkpoint, monkeypatch):
    import timm

    build = Mock(return_value=TinyRoi())
    monkeypatch.setattr(timm, "create_model", build)
    EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    build.assert_called_once_with(BACKBONE, pretrained=False, in_chans=4, num_classes=4)


def test_empty_view_is_non_ai_without_rgb_features_or_network(checkpoint):
    classifier = EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    classifier.model = Mock(side_effect=AssertionError("empty view reached network"))
    assert classifier.predict(None, torch.zeros(1, 1, 1, 1), None) == dict(
        class_id=3, label="non-ai", confidence=None, probabilities=None, empty_view=True)
    classifier.model.assert_not_called()


@pytest.mark.parametrize("field,value", [("classes", list(reversed(CLASSES))),
                                         ("architecture", "other"), ("view", "full"), ("size", 448)])
def test_wrong_metadata_is_rejected(checkpoint, field, value):
    path, saved = checkpoint
    saved["args"][field] = value
    torch.save(saved, path)
    with pytest.raises(ValueError, match="Unsupported"):
        EditSourceClassifier(path, "cpu", B_SHA)


@pytest.mark.parametrize("field,value", [("dimension", 512), ("feature_blocks", [16, 512, 8]),
                                         ("detector_sha256", "a" * 64)])
def test_wrong_embedding_layout_or_frozen_detector_is_rejected(checkpoint, field, value):
    path, saved = checkpoint
    saved["args"]["cache"][field] = value
    torch.save(saved, path)
    with pytest.raises(ValueError, match="Unsupported"):
        EditSourceClassifier(path, "cpu", B_SHA)


def test_checkpoint_class_order_and_state_shapes_are_validated(checkpoint):
    path, saved = checkpoint
    original = deepcopy(saved)
    saved["classes"] = tuple(reversed(CLASSES))
    torch.save(saved, path)
    with pytest.raises(ValueError, match="Unsupported"):
        EditSourceClassifier(path, "cpu", B_SHA)
    original["model"]["classifier.weight"] = torch.ones(4, 536)
    torch.save(original, path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        EditSourceClassifier(path, "cpu", B_SHA)


@pytest.mark.parametrize("field,value", [("std", 0.), ("std", -1.), ("mean", float("nan")),
                                         ("roi.projection.weight", float("inf"))])
def test_invalid_weights_or_normalization_are_rejected(checkpoint, field, value):
    path, saved = checkpoint
    saved["model"][field].fill_(value)
    torch.save(saved, path)
    with pytest.raises(ValueError, match="Invalid"):
        EditSourceClassifier(path, "cpu", B_SHA)


@pytest.mark.parametrize("mask", [torch.zeros(1, 8, 8), torch.zeros(2, 1, 8, 8),
                                  torch.zeros(1, 1, 0, 8), torch.full((1, 1, 8, 8), float("nan")),
                                  torch.full((1, 1, 8, 8), 2.)])
def test_invalid_mask_is_rejected_before_empty_fallback(checkpoint, mask):
    classifier = EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    with pytest.raises(ValueError, match="mask"):
        classifier.predict(None, mask)


def test_invalid_feature_layout_and_nonfinite_values_are_rejected():
    maps = feature_maps()
    mask = torch.ones(1, 1, 8, 8)
    with pytest.raises(ValueError, match="feature maps"):
        pool_features(None, mask)
    with pytest.raises(ValueError, match="channels"):
        pool_features(tuple(reversed(maps)), mask)
    maps[0][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        pool_features(maps, mask)


@pytest.mark.parametrize("logits", [torch.tensor([[float("nan"), 0., 0., 0.]]), torch.zeros(1, 3)])
def test_invalid_logits_are_rejected(checkpoint, logits):
    classifier = EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    classifier.model = Mock(return_value=logits)
    with pytest.raises(RuntimeError, match="invalid prediction"):
        classifier.predict(feature_maps(), torch.ones(1, 1, SIZE, SIZE),
                           np.zeros((SIZE, SIZE, 3), dtype=np.uint8))


class StubEncoder(torch.nn.Module):
    def forward(self, rgb):
        return [rgb, rgb.mean(1, keepdim=True).expand(-1, 512, -1, -1)]


class StubSegmenter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Module()
        self.net.encoder = StubEncoder()
        self.net.segmentation_head = torch.nn.Conv2d(8, 1, 1)
        self.forensic = torch.nn.Conv2d(3, 16, 1)
        self.calls = 0

    def forward(self, rgb):
        self.calls += 1
        self.net.encoder(rgb)
        forensic = self.forensic(rgb)
        decoded = forensic[:, :8] + 2
        self.expected_features = (rgb.mean(1, keepdim=True).expand(-1, 512, -1, -1), forensic, decoded)
        self.result = self.net.segmentation_head(decoded), rgb.mean((1, 2, 3))[:, None]
        return self.result


def test_hooks_reuse_original_forward_and_exact_feature_tensors():
    segmenter = StubSegmenter().eval()
    wrapped = FeatureSegmenter(segmenter).eval()
    for rgb in (torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)):
        result = wrapped(rgb)
        assert result is segmenter.result
        for actual, expected in zip(wrapped.feature_maps, segmenter.expected_features):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert wrapped.feature_maps[1] is segmenter.expected_features[1]
        assert wrapped.feature_maps[2] is segmenter.expected_features[2]
    assert segmenter.calls == 2
