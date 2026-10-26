"""Check same-pass B352 pooling and trusted StandardScaler/RBF SVM attribution."""

import hashlib
import json
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from services.inference.edit_source import (CLASSES, FEATURE_BLOCKS, FEATURE_DIM, RELEASE, SIZE,
                                           EditSourceClassifier, FeatureSegmenter, pool_features)

B_SHA = "b" * 64


def feature_maps():
    generator = torch.Generator().manual_seed(42)
    return tuple(torch.randn(1, channels, side, side, generator=generator)
                 for channels, side in zip(FEATURE_BLOCKS, (2, 4, 8)))


def save_checkpoint(path, saved, manifest):
    joblib.dump(saved, path, compress=3)
    manifest["checkpoint"].update(bytes=path.stat().st_size,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_name("manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def checkpoint(tmp_path):
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(11)
    features = np.zeros((12, FEATURE_DIM), dtype=np.float32)
    targets = np.tile(np.arange(3), 4)
    features[:, :8] = rng.normal(0, .05, (12, 8))
    features[np.arange(12), targets] += 3
    model = Pipeline([("scaler", StandardScaler()),
                      ("classifier", SVC(C=10, gamma=.001, kernel="rbf", probability=False))])
    model.fit(features, targets)
    saved = dict(classes=CLASSES, model=model, feature_dimension=FEATURE_DIM,
                 empty_unknown_fallback=True, seed=42, features_sha256="f" * 64)
    manifest = dict(segmenter_release=RELEASE, detector_sha256=B_SHA, roi_size=SIZE, classes=list(CLASSES),
                    feature_dimension=FEATURE_DIM, feature_blocks=list(FEATURE_BLOCKS),
                    checkpoint=dict(name="best.joblib", weight_source="sklearn"))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(selected_run=RELEASE)))
    directory = tmp_path / "edit_source"
    directory.mkdir()
    path = directory / "best.joblib"
    manifest["segmenter_manifest_sha256"] = hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    save_checkpoint(path, saved, manifest)
    return path, saved, manifest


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


def test_loaded_svm_matches_direct_scaled_prediction_without_fake_probabilities(checkpoint):
    path, saved, _ = checkpoint
    classifier = EditSourceClassifier(path, "cpu", B_SHA)
    maps = feature_maps()
    mask = torch.ones(1, 1, SIZE, SIZE)
    features = pool_features(maps, mask).numpy()
    index = int(saved["model"].predict(features)[0])
    assert classifier.predict(maps, mask) == dict(
        class_id=index, label=CLASSES[index], confidence=None, probabilities=None, empty_view=False)
    np.testing.assert_array_equal(classifier.model.predict(features), saved["model"].predict(features))
    assert classifier.classes == ("ps", "flux1dev", "flux1filldev")
    np.testing.assert_array_equal(classifier.model.classes_, [0, 1, 2])


@pytest.mark.parametrize("field,value", [("segmenter_release", "old"), ("roi_size", 384),
                                         ("feature_dimension", 537), ("feature_blocks", [16, 512, 8]),
                                         ("detector_sha256", "a" * 64), ("segmenter_manifest_sha256", "0" * 64),
                                         ("classes", ["ps", "flux1dev", "flux1filldev", "non-ai"])])
def test_release_layout_and_b_identity_rejected_before_joblib_load(checkpoint, monkeypatch, field, value):
    path, _, manifest = checkpoint
    manifest[field] = value
    path.with_name("manifest.json").write_text(json.dumps(manifest))
    load = Mock(side_effect=AssertionError("untrusted artifact reached pickle"))
    monkeypatch.setattr(joblib, "load", load)
    with pytest.raises(ValueError, match="Unsupported source"):
        EditSourceClassifier(path, "cpu", B_SHA)
    load.assert_not_called()


@pytest.mark.parametrize("change", ["name", "size", "sha", "weight_source", "same_size_tampering"])
def test_integrity_is_verified_before_joblib_load(checkpoint, monkeypatch, change):
    path, _, manifest = checkpoint
    if change == "same_size_tampering":
        payload = bytearray(path.read_bytes())
        payload[len(payload)//2] ^= 1
        path.write_bytes(payload)
    else:
        field, value = {"name": ("name", "other.joblib"), "size": ("bytes", 1),
                        "sha": ("sha256", "0"*64), "weight_source": ("weight_source", "model")}[change]
        manifest["checkpoint"][field] = value
        path.with_name("manifest.json").write_text(json.dumps(manifest))
    load = Mock(side_effect=AssertionError("unverified artifact reached pickle"))
    monkeypatch.setattr(joblib, "load", load)
    with pytest.raises(ValueError, match="trusted release manifest"):
        EditSourceClassifier(path, "cpu", B_SHA)
    load.assert_not_called()


@pytest.mark.parametrize("field,value", [("classes", tuple(reversed(CLASSES))),
                                         ("feature_dimension", 537), ("empty_unknown_fallback", False),
                                         ("zero_non_ai_fallback", True)])
def test_artifact_contract_is_checked(checkpoint, field, value):
    path, saved, manifest = checkpoint
    saved[field] = value
    save_checkpoint(path, saved, manifest)
    with pytest.raises(ValueError, match="Unsupported source artifact"):
        EditSourceClassifier(path, "cpu", B_SHA)


@pytest.mark.parametrize("field,value", [("C", 1), ("gamma", .01), ("probability", True), ("kernel", "linear")])
def test_other_svm_parameters_are_not_silently_accepted(checkpoint, field, value):
    path, saved, manifest = checkpoint
    setattr(saved["model"].named_steps["classifier"], field, value)
    save_checkpoint(path, saved, manifest)
    with pytest.raises(ValueError, match="SVM parameters"):
        EditSourceClassifier(path, "cpu", B_SHA)


def test_four_class_svm_cannot_hide_behind_three_class_artifact_metadata(checkpoint):
    path, saved, manifest = checkpoint
    saved["model"].named_steps["classifier"].classes_ = np.arange(4)
    save_checkpoint(path, saved, manifest)
    with pytest.raises(ValueError, match="SVM parameters"):
        EditSourceClassifier(path, "cpu", B_SHA)


@pytest.mark.parametrize("field,value", [("scale_", 0.), ("scale_", float("inf")), ("mean_", float("nan"))])
def test_invalid_scaling_is_rejected(checkpoint, field, value):
    path, saved, manifest = checkpoint
    getattr(saved["model"].named_steps["scaler"], field)[0] = value
    save_checkpoint(path, saved, manifest)
    with pytest.raises(ValueError, match="Invalid source scaling"):
        EditSourceClassifier(path, "cpu", B_SHA)


def test_empty_roi_and_exact_zero_features_return_unknown_without_svm(checkpoint):
    classifier = EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    classifier.model = Mock()
    expected = dict(class_id=None, label="unknown", confidence=None, probabilities=None, empty_view=True)
    assert classifier.predict(None, torch.zeros(1, 1, 1, 1)) == expected
    zero_maps = tuple(torch.zeros_like(value) for value in feature_maps())
    assert classifier.predict(zero_maps, torch.ones(1, 1, SIZE, SIZE)) == expected
    classifier.model.predict.assert_not_called()


@pytest.mark.parametrize("mask", [torch.zeros(1, 8, 8), torch.zeros(2, 1, 8, 8),
                                  torch.zeros(1, 1, 0, 8), torch.full((1, 1, 8, 8), float("nan")),
                                  torch.full((1, 1, 8, 8), 2.), torch.ones(1, 1, 384, 384)])
def test_invalid_mask_is_rejected_before_prediction(checkpoint, mask):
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


@pytest.mark.parametrize("prediction", [np.array([3]), np.array([4]), np.array([0, 1]), np.array([float("nan")])])
def test_invalid_svm_predictions_are_rejected(checkpoint, prediction):
    classifier = EditSourceClassifier(checkpoint[0], "cpu", B_SHA)
    classifier.model = Mock()
    classifier.model.predict.return_value = prediction
    with pytest.raises(RuntimeError, match="invalid prediction"):
        classifier.predict(feature_maps(), torch.ones(1, 1, SIZE, SIZE))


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
