"""Trusted SVM attribution from same-pass, mask-pooled B352 detector features."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .prepare_model import sha256


CLASSES = ("ps", "flux1dev", "flux1filldev")
FEATURE_BLOCKS = (512, 16, 8)
FEATURE_DIM = sum(FEATURE_BLOCKS)
SIZE = 352
RELEASE = "roi_soup_r480x_fill_nogate"


def pool_features(feature_maps, mask):
    """Match training's FP32 area-weighted means, preserving small mask regions."""
    if mask.ndim != 4 or mask.shape[0] != 1 or mask.shape[1] != 1 or min(mask.shape) < 1:
        raise ValueError("mask must be a nonempty 1x1xHxW tensor")
    occupancy = mask.float()
    if not torch.isfinite(occupancy).all() or (occupancy < 0).any() or (occupancy > 1).any():
        raise ValueError("mask occupancy must be finite and in [0, 1]")
    if feature_maps is None or len(feature_maps) != len(FEATURE_BLOCKS):
        raise ValueError("expected encoder, forensic and decoder feature maps")
    pooled = []
    for features, channels in zip(feature_maps, FEATURE_BLOCKS):
        if (features.ndim != 4 or min(features.shape) < 1 or features.shape[:2] != (1, channels)
                or features.device != mask.device):
            raise ValueError("feature maps must match the expected channels, mask batch and device")
        weights = F.interpolate(occupancy, size=features.shape[-2:], mode="area")
        area = weights.sum(dim=(2, 3))
        numerator = (features.float() * weights).sum(dim=(2, 3))
        mean = numerator / area.clamp_min(torch.finfo(torch.float32).tiny)
        pooled.append(torch.where(area > 0, mean, torch.zeros_like(mean)))
    result = torch.cat(pooled, dim=1)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite pooled detector features")
    return result


class FeatureSegmenter(torch.nn.Module):
    """Capture B tensors once; CUDA graph replay updates their retained storage in place."""

    def __init__(self, segmenter):
        super().__init__()
        self.segmenter = segmenter
        self._feature_maps = [None, None, None]
        segmenter.net.encoder.register_forward_hook(self._encoder_features)
        segmenter.forensic.register_forward_hook(self._forensic_features)
        segmenter.net.segmentation_head.register_forward_pre_hook(self._decoder_features)

    def _encoder_features(self, module, inputs, output):
        self._feature_maps[0] = output[-1]

    def _forensic_features(self, module, inputs, output):
        self._feature_maps[1] = output

    def _decoder_features(self, module, inputs):
        self._feature_maps[2] = inputs[0]

    @property
    def feature_maps(self):
        return tuple(self._feature_maps)

    def forward(self, rgb):
        self._feature_maps = [None, None, None]
        result = self.segmenter(rgb)
        if any(value is None for value in self._feature_maps):
            raise RuntimeError("B segmenter did not expose the expected feature maps")
        return result


class EditSourceClassifier:
    def __init__(self, checkpoint: Path, device: str, detector_sha256: str):
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        checkpoint = Path(checkpoint)
        manifest = json.loads((checkpoint.parent / "manifest.json").read_text())
        if (manifest.get("segmenter_release") != RELEASE or manifest.get("roi_size") != SIZE
                or manifest.get("classes") != list(CLASSES)
                or manifest.get("feature_dimension") != FEATURE_DIM
                or manifest.get("feature_blocks") != list(FEATURE_BLOCKS)
                or manifest.get("detector_sha256") != detector_sha256
                or manifest.get("segmenter_manifest_sha256") != sha256(checkpoint.parent.parent / "manifest.json")):
            raise ValueError("Unsupported source release, ROI size, feature layout or B checkpoint")
        expected = manifest["checkpoint"]
        if (checkpoint.name != "best.joblib" or expected["name"] != checkpoint.name
                or expected.get("weight_source") != "sklearn" or expected["bytes"] != checkpoint.stat().st_size
                or expected["sha256"] != sha256(checkpoint)):
            raise ValueError("Source checkpoint does not match the trusted release manifest")
        saved = joblib.load(checkpoint)
        if (not isinstance(saved, dict) or tuple(saved.get("classes", ())) != CLASSES
                or saved.get("feature_dimension") != FEATURE_DIM
                or saved.get("empty_unknown_fallback") is not True
                or "zero_non_ai_fallback" in saved):
            raise ValueError("Unsupported source artifact classes, dimensions or empty-vector policy")
        model = saved.get("model")
        if not isinstance(model, Pipeline) or list(model.named_steps) != ["scaler", "classifier"]:
            raise ValueError("Source model must be StandardScaler followed by RBF SVC")
        scaler, classifier = model.named_steps["scaler"], model.named_steps["classifier"]
        if (not isinstance(scaler, StandardScaler) or not scaler.with_mean or not scaler.with_std
                or not isinstance(classifier, SVC)
                or classifier.kernel != "rbf" or classifier.C != 10 or classifier.gamma != .001
                or classifier.probability or getattr(model, "n_features_in_", None) != FEATURE_DIM
                or not np.array_equal(classifier.classes_, np.arange(len(CLASSES)))):
            raise ValueError("Unsupported source SVM parameters, dimensions or class order")
        if (scaler.mean_.shape != (FEATURE_DIM,) or scaler.scale_.shape != (FEATURE_DIM,)
                or not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all()
                or (scaler.scale_ <= 0).any() or not np.isfinite(classifier.support_vectors_).all()
                or not np.isfinite(classifier.dual_coef_).all() or not np.isfinite(classifier.intercept_).all()):
            raise ValueError("Invalid source scaling or SVM coefficients")
        self.classes, self.model = CLASSES, model

    @torch.inference_mode()
    def predict(self, feature_maps, mask: torch.Tensor, rgb_roi: np.ndarray | None = None) -> dict:
        if mask.ndim != 4 or mask.shape[:2] != (1, 1) or min(mask.shape) < 1:
            raise ValueError("mask must be a nonempty 1x1xHxW tensor")
        if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
            raise ValueError("mask occupancy must be finite and in [0, 1]")
        if not mask.any():
            return {"class_id": None, "label": "unknown", "confidence": None,
                    "probabilities": None, "empty_view": True}
        if mask.shape[-2:] != (SIZE, SIZE):
            raise ValueError("source mask must cover the native B352 ROI")
        embeddings = pool_features(feature_maps, mask).cpu().numpy()
        if not embeddings.any():
            return {"class_id": None, "label": "unknown", "confidence": None,
                    "probabilities": None, "empty_view": True}
        prediction = np.asarray(self.model.predict(embeddings))
        if prediction.shape != (1,) or not np.isin(prediction, np.arange(len(self.classes))).all():
            raise RuntimeError("Edit-source model returned an invalid prediction")
        index = int(prediction[0])
        return {"class_id": index, "label": self.classes[index],
                "confidence": None, "probabilities": None,
                "empty_view": False}
