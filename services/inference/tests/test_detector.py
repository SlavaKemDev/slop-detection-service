"""Small deterministic networks exercise the frozen A/B inference policy."""

import hashlib
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from services.inference.detector import Detector, Prediction
from services.inference.edit_source import CLASSES


class TinyModel(torch.nn.Module):
    def __init__(self, size, probability=None, cls_probability=0.01):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.probability = torch.full((size, size), 0.8) if probability is None else probability
        self.cls_probability = cls_probability
        self.calls = 0

    def forward(self, tensor):
        self.calls += 1
        self.input = tensor.detach().clone()
        return (torch.logit(self.probability)[None, None],
                torch.logit(torch.tensor([[self.cls_probability]])))


@pytest.fixture
def release(tmp_path):
    policy = dict(select="mass", fuse="replace", mask_t=0.60, mask_t_out=0.75, cls_t=0.0, fill_k=0.0099)
    common = dict(encoder="tu-maxvit_tiny_tf_512.in1k", architecture="combined", decoder="unet",
                  decoder_channels=[128, 64, 32, 16, 8], forensic_size=None,
                  no_forensic_stem=False, forensic_activation="abs", no_decoder_attention=True,
                  no_deep_supervision=False, classifier_mode="encoder", mask_evidence_fraction=0.005,
                  input_unshuffle=1, image_classifier=True, channels_last=True, drop_path=0.1)
    payloads = {
        name: dict(args=dict(common, size=size, img_size=size, native_crop=name == "B"),
                   model={"anchor": torch.tensor(-1.0)}, ema={"anchor": torch.tensor(float(i + 2))})
        for i, (name, size) in enumerate((("A", 480), ("B", 352)))
    }

    def save():
        checkpoints = {}
        for name, payload in payloads.items():
            path = tmp_path / f"{name}.pth"
            torch.save(payload, path)
            checkpoints[name] = dict(name=path.name, bytes=path.stat().st_size,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(), weight_source="ema")
        manifest = dict(selected_run="roi_soup_r480x_fill_nogate", policy=policy, checkpoints=checkpoints,
                        postprocessing=dict(minimum_area_fraction=.01, below_minimum="empty"))
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path / "A.pth"

    return payloads, policy, save


@pytest.fixture
def classifier_release(tmp_path, release):
    checkpoint_a = release[2]()
    b_sha = json.loads((checkpoint_a.parent / "manifest.json").read_text())["checkpoints"]["B"]["sha256"]
    directory = tmp_path / "edit_source"
    directory.mkdir()
    checkpoint = directory / "best.joblib"
    checkpoint.write_bytes(b"verified classifier fixture")
    manifest = dict(segmenter_release="roi_soup_r480x_fill_nogate", selected_run="edit_source_svm_best",
                    detector_sha256=b_sha, roi_size=352, feature_dimension=536, feature_blocks=[512, 16, 8],
                    classes=list(CLASSES),
                    segmenter_manifest_sha256=hashlib.sha256((checkpoint_a.parent / "manifest.json").read_bytes()).hexdigest(),
                    checkpoint=dict(name="best.joblib", bytes=checkpoint.stat().st_size,
                                    sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                    weight_source="sklearn"))
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return checkpoint, manifest


def make_detector(monkeypatch, checkpoint, model_a=None, model_b=None, classifier_checkpoint=None):
    import aic.model

    model_a = TinyModel(480) if model_a is None else model_a
    model_b = TinyModel(352) if model_b is None else model_b
    build = Mock(side_effect=[model_a, model_b])
    monkeypatch.setattr(aic.model, "build_model", build)
    detector = Detector(checkpoint, "cpu", classifier_checkpoint=classifier_checkpoint)
    assert build.call_count == 2
    assert all(call.kwargs["encoder_weights"] is None for call in build.call_args_list)
    assert model_a.anchor.item() == 2.0 and model_b.anchor.item() == 3.0
    assert detector.precision == "float32"
    assert set(detector.checkpoint_sha256) == {"A", "B"}
    return detector, model_a, model_b


def test_raw_rgb_bicubic_preprocessing_and_resize_before_threshold(monkeypatch, release):
    _, _, save = release
    probability = torch.full((480, 480), 0.2)
    probability[:, :240] = 0.9
    detector, model_a, model_b = make_detector(monkeypatch, save(), TinyModel(480, probability))
    rgb = np.random.default_rng(42).integers(0, 256, (11, 17, 3), dtype=np.uint8)
    result = detector.predict(Image.fromarray(rgb))
    expected_input = cv2.resize(rgb, (480, 480), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    np.testing.assert_allclose(model_a.input[0].permute(1, 2, 0).numpy(), expected_input, atol=1e-7)
    expected_mask = cv2.resize(probability.numpy(), (17, 11), interpolation=cv2.INTER_LINEAR) >= 0.75
    np.testing.assert_array_equal(result.mask, expected_mask.astype(np.uint8) * 255)
    assert result.mask.dtype == np.uint8 and result.mask.shape == (11, 17)
    assert result.inference_ms >= 0 and model_b.calls == 0
    assert result.roi is None


def test_mass_selected_native_crop_replaces_a_with_distinct_threshold(monkeypatch, release):
    _, _, save = release
    probability_a = torch.full((480, 480), 0.58)
    probability_a[260:, 260:] = 0.95
    probability_b = torch.full((352, 352), 0.59)
    probability_b[176:] = 0.7
    detector, _, model_b = make_detector(monkeypatch, save(), TinyModel(480, probability_a),
                                          TinyModel(352, probability_b))
    rgb = np.random.default_rng(7).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    result = detector.predict(Image.fromarray(rgb))
    # The high-probability bottom-right quadrant wins the mass window; B sees its native pixels.
    np.testing.assert_allclose(model_b.input[0].permute(1, 2, 0).numpy(),
                               rgb[416:, 416:].astype(np.float32) / 255, atol=1e-7)
    expected = np.zeros((768, 768), dtype=np.uint8)
    expected[592:, 416:] = 255
    np.testing.assert_array_equal(result.mask, expected)
    assert result.roi == (416, 416, 352, 352)
    assert model_b.calls == 1  # Low class scores do not gate either prediction.


def test_prediction_roi_defaults_to_none_for_existing_callers():
    mask = np.zeros((2, 3), dtype=np.uint8)
    result = Prediction(mask, 1.0)
    assert result.roi is None and result.mask is mask and result.edit_source is None


@pytest.mark.parametrize("pixels,retained", [(0, 0), (1999, 0), (2000, 2000), (2001, 2001)])
def test_minimum_full_frame_area_precedes_source_pooling(pixels, retained):
    detector = Detector.__new__(Detector)
    detector.device = "cpu"
    detector.policy = dict(mask_t=.6, mask_t_out=.75, fill_k=.0099)
    probability = np.full((400, 500), .1, dtype=np.float32)
    roi_mask = np.zeros((352, 352), dtype=bool)
    roi_mask.flat[:pixels] = True
    probability[:352, :352][roi_mask] = .9
    covered = np.zeros_like(probability, dtype=bool)
    covered[:352, :352] = True
    detector._roi_probability = Mock(return_value=(probability, covered))
    detector.feature_segmenter = Mock(feature_maps=(object(),))
    detector.edit_source_classifier = Mock()
    detector.edit_source_classifier.predict.return_value = dict(class_id=0, label="ps", empty_view=False)
    result = detector.predict(Image.new("RGB", (500, 400)))
    assert np.count_nonzero(result.mask) == retained
    assert result.roi == (0, 0, 352, 352)
    if retained:
        features, source_mask, _ = detector.edit_source_classifier.predict.call_args.args
        assert features is detector.feature_segmenter.feature_maps
        assert int(source_mask.sum()) == retained
        assert result.edit_source["label"] == "ps"
    else:
        detector.edit_source_classifier.predict.assert_not_called()
        assert result.edit_source == dict(class_id=None, label="non-ai", confidence=None,
                                          probabilities=None, empty_view=True)
    assert result.mask.dtype == np.uint8
    assert set(np.unique(result.mask)) <= {0, 255}


def test_positive_frame_with_empty_b_roi_is_unknown_and_api_preserves_nullable_class_id():
    from services.inference.app import prediction_result
    from services.inference.edit_source import EditSourceClassifier

    detector = Detector.__new__(Detector)
    detector.device, detector.model_name = "cpu", "test-release"
    detector.policy = dict(mask_t=.6, mask_t_out=.75, fill_k=.0099)
    probability = np.full((400, 500), .9, dtype=np.float32)
    probability[:352, :352] = .1
    covered = np.zeros_like(probability, dtype=bool)
    covered[:352, :352] = True
    detector._roi_probability = Mock(return_value=(probability, covered))
    detector.feature_segmenter = Mock(feature_maps=(object(),))
    source = EditSourceClassifier.__new__(EditSourceClassifier)
    source.classes, source.model = CLASSES, Mock()
    detector.edit_source_classifier = source
    image = Image.new("RGB", (500, 400))
    result = detector.predict(image)
    assert result.edit_source == dict(class_id=None, label="unknown", confidence=None,
                                     probabilities=None, empty_view=True)
    source.model.predict.assert_not_called()
    body = json.loads(json.dumps(prediction_result(image, result, detector)))
    assert body["manipulated"] is True
    assert body["attribution_status"] == "unavailable"
    assert body["edit_source"]["class_id"] is None
    assert body["edit_source"]["label"] == "unknown"


@pytest.mark.parametrize("size", [(1, 1), (10, 10), (1, 101), (352, 352)])
def test_empty_prediction_is_not_replaced_by_archive_fill(monkeypatch, release, size):
    _, _, save = release
    detector, _, _ = make_detector(monkeypatch, save(),
                                    TinyModel(480, torch.full((480, 480), .1)),
                                    TinyModel(352, torch.full((352, 352), .1)))
    assert not detector.predict(Image.new("RGB", size)).mask.any()


def test_feature_capture_is_inside_b_graph_and_replay_retains_live_feature_references(monkeypatch, release):
    import aic.model
    import aic.roi
    from services.inference.edit_source import FeatureSegmenter

    class Encoder(torch.nn.Module):
        def forward(self, rgb):
            return [rgb, rgb.mean((1, 2, 3), keepdim=True).expand(-1, 512, 1, 1).clone()]

    class Forensic(torch.nn.Module):
        def forward(self, rgb):
            gray = torch.nn.functional.adaptive_avg_pool2d(rgb.mean(1, keepdim=True), (4, 4))
            return gray.expand(-1, 16, -1, -1) + 1

    class FeatureModel(TinyModel):
        def __init__(self, size):
            super().__init__(size)
            self.net = torch.nn.Module()
            self.net.encoder = Encoder()
            self.net.segmentation_head = torch.nn.Identity()
            self.forensic = Forensic()

        def to(self, *args, **kwargs):
            return self if args and args[0] == "cuda" else super().to(*args, **kwargs)

        def forward(self, rgb):
            self.net.encoder(rgb)
            forensic = self.forensic(rgb)
            self.net.segmentation_head(forensic[:, :8] + 2)
            return super().forward(rgb)

    graph_sizes = []

    class ReplayGraph(torch.nn.Module):
        def __init__(self, model, size):
            super().__init__()
            self.model = model
            graph_sizes.append(size)
            self.outputs = model(torch.zeros(1, 3, size, size))

        def forward(self, rgb):
            if isinstance(self.model, FeatureSegmenter):
                # Simulate graph replay writing captured storage without invoking Python hooks.
                for value, offset in zip(self.model.feature_maps, (0, 1, 3)):
                    value.copy_(torch.full_like(value, float(rgb.mean()) + offset))
            return self.outputs

    a, b = FeatureModel(480), FeatureModel(352)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(aic.model, "build_model", Mock(side_effect=[a, b]))
    monkeypatch.setattr(aic.roi, "GraphedSegmenter", ReplayGraph)
    detector = Detector(release[2](), "cuda", capture_features=True)
    assert graph_sizes == [480, 352]
    assert isinstance(detector.model_b.model, FeatureSegmenter)
    captured = detector.feature_segmenter.feature_maps
    for brightness in (0, 255):
        result = detector.predict(Image.new("RGB", (512, 400), (brightness,) * 3))
        assert result.roi is not None
        for value, original, offset in zip(detector.feature_segmenter.feature_maps, captured, (0, 1, 3)):
            assert value is original
            torch.testing.assert_close(value, torch.full_like(value, brightness / 255 + offset))
    assert a.calls == b.calls == 1


@pytest.mark.parametrize("shape", [(768, 768), (11, 17)])
def test_classifier_reuses_b_features_raw_roi_and_final_mask_without_changing_segmentation(
        monkeypatch, release, classifier_release, shape):
    import services.inference.edit_source

    class TinyFeatureSegmenter(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.feature_maps = None

        def forward(self, tensor):
            self.feature_maps = [tensor.detach().clone()]
            return self.model(tensor)

    _, _, save = release
    checkpoint = save()
    classifier_checkpoint, manifest = classifier_release
    label = (dict(class_id=2, label="flux1filldev", confidence=0.83, empty_view=False)
             if min(shape) >= 352 else
             dict(class_id=None, label="unknown", confidence=None, empty_view=True))
    classifier = Mock(classes=CLASSES)
    classifier.predict.return_value = label
    constructor = Mock(return_value=classifier)
    wrapper = Mock(side_effect=TinyFeatureSegmenter)
    monkeypatch.setattr(services.inference.edit_source, "EditSourceClassifier", constructor)
    monkeypatch.setattr(services.inference.edit_source, "FeatureSegmenter", wrapper, raising=False)

    def models():
        probability_a = torch.full((480, 480), 0.58)
        probability_a[240:, 240:] = 0.95
        probability_b = torch.full((352, 352), 0.59)
        probability_b[176:] = 0.7
        return TinyModel(480, probability_a), TinyModel(352, probability_b)

    baseline, _, _ = make_detector(monkeypatch, checkpoint, *models())
    attributed, model_a, model_b = make_detector(monkeypatch, checkpoint, *models(),
                                                classifier_checkpoint=classifier_checkpoint)
    rgb = np.random.default_rng(20).integers(0, 256, (*shape, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    expected = baseline.predict(image)
    result = attributed.predict(image)
    constructor.assert_called_once_with(classifier_checkpoint, "cpu", attributed.checkpoint_sha256["B"])
    wrapper.assert_called_once_with(model_b)
    assert attributed.model_a is model_a
    assert attributed.edit_source_model_name == manifest["selected_run"]
    assert attributed.edit_source_checkpoint_sha256 == manifest["checkpoint"]["sha256"]
    assert attributed.edit_source_classes == list(CLASSES)
    classifier.predict.assert_called_once()
    received_features, received_mask, received_rgb = classifier.predict.call_args.args
    assert received_mask.dtype == torch.float32 and received_mask.device.type == "cpu"
    assert expected.roi == result.roi
    assert model_a.calls == 1
    if expected.roi is None:
        assert received_features is None and received_rgb is None and model_b.calls == 0
        torch.testing.assert_close(received_mask, torch.zeros(1, 1, 1, 1))
        assert np.any(expected.mask)
    else:
        x, y, width, height = expected.roi
        assert received_features is attributed.model_b.feature_maps and model_b.calls == 1
        assert received_rgb.dtype == np.uint8 and received_rgb.shape == (352, 352, 3)
        np.testing.assert_array_equal(received_rgb, rgb[y:y + height, x:x + width])
        torch.testing.assert_close(received_features[0], model_b.input)
        np.testing.assert_allclose(received_features[0][0].permute(1, 2, 0).numpy(),
                                   rgb[y:y + height, x:x + width].astype(np.float32) / 255,
                                   atol=1e-7)
        torch.testing.assert_close(received_mask, torch.from_numpy(
            (expected.mask[y:y + height, x:x + width] > 0).astype(np.float32))[None, None])
        assert received_mask.shape == (1, 1, 352, 352)
        assert received_mask.sum() == 176 * 352
    np.testing.assert_array_equal(result.mask, expected.mask)
    assert result.edit_source is label and expected.edit_source is None


@pytest.mark.parametrize("change", ["size", "digest", "same_size_tampering", "name", "weight_source"])
def test_classifier_integrity_is_verified_before_any_segmentation_pickle(
        monkeypatch, release, classifier_release, change):
    import services.inference.edit_source

    _, _, save = release
    checkpoint = save()
    classifier_checkpoint, manifest = classifier_release
    if change == "size":
        manifest["checkpoint"]["bytes"] += 1
    elif change == "digest":
        manifest["checkpoint"]["sha256"] = "0" * 64
    elif change == "same_size_tampering":
        payload = bytearray(classifier_checkpoint.read_bytes())
        payload[0] ^= 1
        classifier_checkpoint.write_bytes(payload)
    elif change == "name":
        manifest["checkpoint"]["name"] = "last.pth"
    else:
        manifest["checkpoint"]["weight_source"] = "ema"
    (classifier_checkpoint.parent / "manifest.json").write_text(json.dumps(manifest))
    load = Mock(side_effect=AssertionError("Unverified classifier allowed segmentation pickle loading"))
    constructor = Mock(side_effect=AssertionError("Unverified classifier reached its loader"))
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(services.inference.edit_source, "EditSourceClassifier", constructor)
    with pytest.raises(ValueError, match="trusted release manifest"):
        Detector(checkpoint, "cpu", classifier_checkpoint=classifier_checkpoint)
    load.assert_not_called()
    constructor.assert_not_called()


@pytest.mark.parametrize("change", ["missing", "different_segmenter"])
def test_missing_or_mismatched_classifier_release_fails_before_loading(
        monkeypatch, release, classifier_release, change):
    _, _, save = release
    checkpoint = save()
    classifier_checkpoint, manifest = classifier_release
    if change == "missing":
        classifier_checkpoint.unlink()
        expected = FileNotFoundError
    else:
        manifest["segmenter_release"] = "roi_soup_sel_nogate"
        (classifier_checkpoint.parent / "manifest.json").write_text(json.dumps(manifest))
        expected = ValueError
    load = Mock(side_effect=AssertionError("Incomplete release reached torch.load"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(expected):
        Detector(checkpoint, "cpu", classifier_checkpoint=classifier_checkpoint)
    load.assert_not_called()


@pytest.mark.parametrize("size", [(1, 2), (351, 512), (512, 7)])
def test_images_too_small_for_native_crop_use_a_only(monkeypatch, release, size):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save())
    result = detector.predict(Image.new("RGB", size))
    assert result.mask.shape == (size[1], size[0]) and np.all(result.mask == 255)
    assert model_a.calls == 1 and model_b.calls == 0
    assert result.roi is None


@pytest.mark.parametrize("name", ["A", "B"])
def test_both_checksums_verified_before_loading_any_pickle(monkeypatch, release, name):
    _, _, save = release
    checkpoint = save()
    tampered = checkpoint.parent / f"{name}.pth"
    tampered.write_bytes(tampered.read_bytes() + b"tampered")
    load = Mock(side_effect=AssertionError("Unverified checkpoint reached torch.load"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="trusted release manifest"):
        Detector(checkpoint, "cpu")
    load.assert_not_called()


def test_postprocessing_contract_is_checked_before_pickle(monkeypatch, release):
    checkpoint = release[2]()
    path = checkpoint.parent / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["postprocessing"]["minimum_area_fraction"] = 0.
    path.write_text(json.dumps(manifest))
    load = Mock(side_effect=AssertionError("unsupported postprocessing reached pickle"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="postprocessing"):
        Detector(checkpoint, "cpu")
    load.assert_not_called()


def test_classifier_is_bound_to_exact_segmenter_manifest(monkeypatch, release, classifier_release):
    checkpoint = release[2]()
    path = checkpoint.parent / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["changed_profile"] = True
    path.write_text(json.dumps(manifest))
    load = Mock(side_effect=AssertionError("different segmenter manifest reached pickle"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="different segmenter"):
        Detector(checkpoint, "cpu", classifier_checkpoint=classifier_release[0])
    load.assert_not_called()


def test_missing_second_checkpoint_fails_before_loading(monkeypatch, release):
    _, _, save = release
    checkpoint = save()
    checkpoint.with_name("B.pth").unlink()
    load = Mock(side_effect=AssertionError("Incomplete release reached torch.load"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(FileNotFoundError):
        Detector(checkpoint, "cpu")
    load.assert_not_called()


@pytest.mark.parametrize("change", ["architecture", "policy", "ema"])
def test_reject_incompatible_release(monkeypatch, release, change):
    import aic.model

    monkeypatch.setattr(aic.model, "build_model", Mock(side_effect=[TinyModel(480), TinyModel(352)]))
    payloads, policy, save = release
    if change == "architecture":
        payloads["B"]["args"]["decoder_channels"] = [64, 32, 16, 8, 8]
    elif change == "policy":
        policy["cls_t"] = 0.99
    else:
        payloads["B"]["ema"] = None
    with pytest.raises(ValueError):
        Detector(save(), "cpu")


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_explicit_unavailable_device_fails_before_loading(monkeypatch, tmp_path, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        Detector(tmp_path / "missing.pth", device)


@pytest.mark.parametrize("name", ["A", "B"])
def test_nonfinite_prediction_fails(monkeypatch, release, name):
    _, _, save = release
    models = dict(A=TinyModel(480), B=TinyModel(352))
    models[name].probability.fill_(float("nan"))
    detector, _, _ = make_detector(monkeypatch, save(), models["A"], models["B"])
    with pytest.raises(RuntimeError, match="non-finite"):
        detector.predict(Image.new("RGB", (768, 768)))
