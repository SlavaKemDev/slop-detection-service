"""Small deterministic networks exercise the frozen A/B inference policy."""

import hashlib
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from services.inference.detector import Detector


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
    policy = dict(select="mass", fuse="replace", mask_t=0.65, mask_t_out=0.55, cls_t=0.0)
    common = dict(encoder="tu-maxvit_tiny_tf_512.in1k", architecture="combined", decoder="unet",
                  decoder_channels=[128, 64, 32, 16, 8], forensic_size=None,
                  no_forensic_stem=False, forensic_activation="abs", no_decoder_attention=True,
                  no_deep_supervision=False, classifier_mode="encoder", mask_evidence_fraction=0.005,
                  input_unshuffle=1, image_classifier=True, channels_last=True, drop_path=0.1)
    payloads = {
        name: dict(args=dict(common, size=size, img_size=size, native_crop=name == "B"),
                   model={"anchor": torch.tensor(-1.0)}, ema={"anchor": torch.tensor(float(i + 2))})
        for i, (name, size) in enumerate((("A", 448), ("B", 384)))
    }

    def save():
        checkpoints = {}
        for name, payload in payloads.items():
            path = tmp_path / f"{name}.pth"
            torch.save(payload, path)
            checkpoints[name] = dict(name=path.name, bytes=path.stat().st_size,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(), weight_source="ema")
        manifest = dict(selected_run="roi_soup_sel_nogate", policy=policy, checkpoints=checkpoints)
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path / "A.pth"

    return payloads, policy, save


def make_detector(monkeypatch, checkpoint, model_a=None, model_b=None):
    import aic.model

    model_a = TinyModel(448) if model_a is None else model_a
    model_b = TinyModel(384) if model_b is None else model_b
    build = Mock(side_effect=[model_a, model_b])
    monkeypatch.setattr(aic.model, "build_model", build)
    detector = Detector(checkpoint, "cpu")
    assert build.call_count == 2
    assert all(call.kwargs["encoder_weights"] is None for call in build.call_args_list)
    assert model_a.anchor.item() == 2.0 and model_b.anchor.item() == 3.0
    assert detector.precision == "float32"
    assert set(detector.checkpoint_sha256) == {"A", "B"}
    return detector, model_a, model_b


def test_raw_rgb_bicubic_preprocessing_and_resize_before_threshold(monkeypatch, release):
    _, _, save = release
    probability = torch.full((448, 448), 0.2)
    probability[:, :224] = 0.9
    detector, model_a, model_b = make_detector(monkeypatch, save(), TinyModel(448, probability))
    rgb = np.random.default_rng(42).integers(0, 256, (11, 17, 3), dtype=np.uint8)
    result = detector.predict(Image.fromarray(rgb))
    expected_input = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    np.testing.assert_allclose(model_a.input[0].permute(1, 2, 0).numpy(), expected_input, atol=1e-7)
    expected_mask = cv2.resize(probability.numpy(), (17, 11), interpolation=cv2.INTER_LINEAR) >= 0.55
    np.testing.assert_array_equal(result.mask, expected_mask.astype(np.uint8) * 255)
    assert result.mask.dtype == np.uint8 and result.mask.shape == (11, 17)
    assert result.inference_ms >= 0 and model_b.calls == 0


def test_mass_selected_native_crop_replaces_a_with_distinct_threshold(monkeypatch, release):
    _, _, save = release
    probability_a = torch.full((448, 448), 0.58)
    probability_a[224:, 224:] = 0.95
    probability_b = torch.full((384, 384), 0.6)
    probability_b[192:] = 0.7
    detector, _, model_b = make_detector(monkeypatch, save(), TinyModel(448, probability_a),
                                          TinyModel(384, probability_b))
    rgb = np.random.default_rng(7).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    result = detector.predict(Image.fromarray(rgb))
    # The high-probability bottom-right quadrant wins the mass window; B sees its native pixels.
    np.testing.assert_allclose(model_b.input[0].permute(1, 2, 0).numpy(),
                               rgb[384:, 384:].astype(np.float32) / 255, atol=1e-7)
    expected = np.full((768, 768), 255, dtype=np.uint8)
    expected[384:576, 384:] = 0
    np.testing.assert_array_equal(result.mask, expected)
    assert model_b.calls == 1  # Low class scores do not gate either prediction.


@pytest.mark.parametrize("size", [(1, 2), (383, 512), (512, 7)])
def test_images_too_small_for_native_crop_use_a_only(monkeypatch, release, size):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save())
    result = detector.predict(Image.new("RGB", size))
    assert result.mask.shape == (size[1], size[0]) and np.all(result.mask == 255)
    assert model_a.calls == 1 and model_b.calls == 0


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

    monkeypatch.setattr(aic.model, "build_model", Mock(side_effect=[TinyModel(448), TinyModel(384)]))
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
    models = dict(A=TinyModel(448), B=TinyModel(384))
    models[name].probability.fill_(float("nan"))
    detector, _, _ = make_detector(monkeypatch, save(), models["A"], models["B"])
    with pytest.raises(RuntimeError, match="non-finite"):
        detector.predict(Image.new("RGB", (768, 768)))


class TileModel(TinyModel):
    def __init__(self, probabilities, cls_probability=0.01, cls_probabilities=None):
        super().__init__(384, cls_probability=cls_probability)
        self.probabilities = iter(probabilities)
        self.cls_probabilities = None if cls_probabilities is None else iter(cls_probabilities)
        self.inputs = []

    def forward(self, tensor):
        self.probability.copy_(torch.as_tensor(next(self.probabilities)))
        if self.cls_probabilities is not None:
            self.cls_probability = next(self.cls_probabilities)
        self.inputs.append(tensor.detach().clone())
        return super().forward(tensor)


def test_advanced_covers_odd_edges_with_native_rgb_tiles(monkeypatch, release):
    _, _, save = release
    model_b = TileModel([0.8] * 6)
    detector, model_a, _ = make_detector(monkeypatch, save(),
                                         model_a=TinyModel(448, torch.zeros((448, 448))), model_b=model_b)
    rgb = np.random.default_rng(8).integers(0, 256, (389, 577, 3), dtype=np.uint8)
    progress = []
    result = detector.predict(Image.fromarray(rgb), mode="advanced",
                              progress=lambda done, total: progress.append((done, total)))

    assert result.mask.shape == (389, 577) and result.mask.dtype == np.uint8
    assert np.all(result.mask == 255), "The final row and column must be covered too"
    assert model_a.calls == 1 and model_b.calls == 6  # The selected ROI is already the first grid tile.
    assert progress == [(done, 6) for done in range(7)]
    expected_tiles = [rgb[y:y + 384, x:x + 384] for y in (0, 5) for x in (0, 192, 193)]
    for tensor, expected in zip(model_b.inputs, expected_tiles, strict=True):
        np.testing.assert_allclose(tensor[0].permute(1, 2, 0).numpy(),
                                   expected.astype(np.float32) / 255, atol=1e-7)


def test_advanced_averages_probabilities_before_thresholding(monkeypatch, release):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save(),
                                               model_a=TinyModel(448, torch.zeros((448, 448))),
                                               model_b=TileModel([0.9, 0.5]))
    result = detector.predict(Image.new("RGB", (576, 384)), mode="advanced")

    assert np.all(result.mask[:, :192] == 255)
    assert np.all(result.mask[:, 384:] == 0)
    assert np.all(result.mask[:, 288] == 255)  # Probability average is about 0.7; binary voting is about 0.5.
    assert np.all(result.mask[:, 383] == 0)  # The right crop's center outweighs the left crop's edge.
    assert model_a.calls == 1 and model_b.calls == 2


@pytest.mark.parametrize("neighbor_continues", [False, True])
def test_advanced_blends_selected_roi_edges_and_neighbor_continuation(monkeypatch, release,
                                                                    neighbor_continues):
    _, _, save = release
    probability_a = torch.zeros((448, 448))
    probability_a[:, 75:373] = 0.95  # A selects native x=96, between the two regular grid tiles.
    model_b = TileModel([0.9, 0.9, 0.9 if neighbor_continues else 0.5, 0.5])
    detector, model_a, _ = make_detector(monkeypatch, save(),
                                         model_a=TinyModel(448, probability_a), model_b=model_b)
    rgb = np.random.default_rng(10).integers(0, 256, (384, 576, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)

    normal = detector.predict(image, mode="normal")
    assert np.all(normal.mask[:, 96:480] == 255)
    assert np.all(normal.mask[:, :64] == 0)
    progress = []
    advanced = detector.predict(image, mode="advanced",
                                progress=lambda done, total: progress.append((done, total)))

    assert np.all(advanced.mask[:, 288] == 255)
    assert np.all(advanced.mask[:, 479:] == 0), "A crop-edge response must not force a rectangular border"
    expected_left = 255 if neighbor_continues else 0
    assert np.all(advanced.mask[:, 96] == expected_left)
    assert np.all(advanced.mask[:, :64] == expected_left), "Continuation needs support from a neighboring crop"
    assert model_a.calls == 2 and model_b.calls == 4
    assert progress == [(done, 3) for done in range(4)]
    for tensor, x in zip(model_b.inputs, (96, 96, 0, 192), strict=True):
        np.testing.assert_allclose(tensor[0].permute(1, 2, 0).numpy(),
                                   rgb[:, x:x + 384].astype(np.float32) / 255, atol=1e-7)


@pytest.mark.parametrize("size", [(1, 2), (383, 512), (512, 7)])
def test_advanced_reflect_pads_small_images_and_restores_size(monkeypatch, release, size):
    _, _, save = release
    model_b = TileModel([0.8] * 2)
    detector, model_a, _ = make_detector(monkeypatch, save(),
                                         model_a=TinyModel(448, torch.zeros((448, 448))), model_b=model_b)
    rgb = np.random.default_rng(9).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    result = detector.predict(Image.fromarray(rgb), mode="advanced")

    assert result.mask.shape == (size[1], size[0]) and np.all(result.mask == 255)
    assert model_a.calls == 0
    padded = np.pad(rgb, ((0, max(0, 384 - size[1])), (0, max(0, 384 - size[0])), (0, 0)),
                    mode="reflect")
    np.testing.assert_allclose(model_b.inputs[0][0].permute(1, 2, 0).numpy(),
                               padded[:384, :384].astype(np.float32) / 255, atol=1e-7)


@pytest.mark.parametrize("cancel_after", [0, 1, 2])
def test_advanced_cancellation_never_returns_partial_mask(monkeypatch, release, cancel_after):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save())
    progress = []
    with pytest.raises(InterruptedError):
        detector.predict(Image.new("RGB", (576, 384)), mode="advanced",
                         progress=lambda done, total: progress.append((done, total)),
                         cancelled=lambda: bool(progress) and progress[-1][0] >= cancel_after)

    assert model_a.calls == 1 and model_b.calls == max(1, cancel_after)
    assert progress == [(done, 2) for done in range(cancel_after + 1)]


def test_advanced_cancellation_before_roi_preparation_skips_models(monkeypatch, release):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save())
    progress = Mock()
    with pytest.raises(InterruptedError):
        detector.predict(Image.new("RGB", (576, 384)), mode="advanced",
                         progress=progress, cancelled=lambda: True)
    assert model_a.calls == 0 and model_b.calls == 0
    progress.assert_not_called()


@pytest.mark.parametrize("field", ["probability", "cls_probability"])
def test_advanced_rejects_nonfinite_tile_predictions(monkeypatch, release, field):
    _, _, save = release
    model_b = TileModel([0.8, float("nan")])
    if field == "cls_probability":
        model_b = TileModel([0.8] * 2, cls_probabilities=[0.01, float("nan")])
    detector, model_a, _ = make_detector(monkeypatch, save(), model_b=model_b)
    progress = []
    with pytest.raises(RuntimeError, match="non-finite"):
        detector.predict(Image.new("RGB", (576, 384)), mode="advanced",
                         progress=lambda done, total: progress.append((done, total)))

    assert model_a.calls == 1 and model_b.calls == 2
    assert progress == [(0, 2), (1, 2)]


def test_unknown_inference_mode_fails_without_model_calls(monkeypatch, release):
    _, _, save = release
    detector, model_a, model_b = make_detector(monkeypatch, save())
    with pytest.raises(ValueError):
        detector.predict(Image.new("RGB", (384, 384)), mode="turbo")
    assert model_a.calls == 0 and model_b.calls == 0
