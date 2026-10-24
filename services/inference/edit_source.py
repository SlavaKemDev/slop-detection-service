"""Attribution from masked native RGB fused with the existing B384 detector features."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


CLASSES = ("ps", "flux1dev", "flux1filldev", "non-ai")
BACKBONE = "mobilenetv3_small_100.lamb_in1k"
ARCHITECTURE = BACKBONE + "+frozen_b_roi536"
FEATURE_BLOCKS = (512, 16, 8)
FEATURE_DIM = sum(FEATURE_BLOCKS)
SIZE = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def roi_input(rgb: np.ndarray, mask: np.ndarray):
    """Match training's masked native ImageNet RGB plus binary occupancy, without resize."""
    rgb, mask = np.asarray(rgb), np.asarray(mask)
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB ROI must be a native uint8 384x384x3 array")
    if mask.shape != (SIZE, SIZE):
        raise ValueError("mask must match the native 384x384 RGB ROI")
    occupancy = (mask > 0).astype(np.float32)[..., None]
    features = np.concatenate((((rgb.astype(np.float32) / 255 - MEAN) / STD)
                               * occupancy, occupancy), axis=2)
    return torch.from_numpy(np.ascontiguousarray(features.transpose(2, 0, 1)))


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
    """Read B's original intermediate tensors without repeating or changing its forward."""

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


class RoiEmbeddingClassifier(torch.nn.Module):
    def __init__(self, roi):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("std", torch.ones(FEATURE_DIM))
        self.roi_dim = roi.get_classifier().in_features
        if self.roi_dim != 1024:
            raise ValueError("ROI backbone must expose 1024 pre-logit features")
        roi.reset_classifier(0)
        self.roi = roi
        self.classifier = torch.nn.Linear(self.roi_dim + FEATURE_DIM, len(CLASSES))

    def forward(self, images, embeddings):
        rgb_features = self.roi(images)
        if rgb_features.shape != (images.shape[0], self.roi_dim):
            raise RuntimeError("ROI backbone returned an unexpected pre-logit shape")
        normalized = (embeddings.detach().float() - self.mean) / self.std
        return self.classifier(torch.cat((rgb_features, normalized), dim=1))


class EditSourceClassifier:
    def __init__(self, checkpoint: Path, device: str, detector_sha256: str):
        import timm

        # The caller verifies the release size and SHA256 before loading.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        args = saved["args"]
        cache = args["cache"]
        if (tuple(saved["classes"]) != CLASSES or tuple(args["classes"]) != CLASSES
                or args["architecture"] != ARCHITECTURE or args["view"] != "roi" or args["size"] != SIZE
                or cache["dimension"] != FEATURE_DIM
                or tuple(cache["feature_blocks"]) != FEATURE_BLOCKS
                or cache["detector_sha256"] != detector_sha256):
            raise ValueError("Unsupported edit-source architecture, class order, embedding layout or B checkpoint")
        self.classes = tuple(saved["classes"])
        self.device = device
        roi = timm.create_model(BACKBONE, pretrained=False, in_chans=4, num_classes=len(CLASSES))
        self.model = RoiEmbeddingClassifier(roi)
        self.model.load_state_dict(saved["model"], strict=True)
        if (any(not torch.isfinite(value).all() for value in self.model.state_dict().values())
                or (self.model.std <= 0).any()):
            raise ValueError("Invalid edit-source weights or normalization")
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, feature_maps, mask: torch.Tensor, rgb_roi: np.ndarray | None = None) -> dict:
        if mask.ndim != 4 or mask.shape[:2] != (1, 1) or min(mask.shape) < 1:
            raise ValueError("mask must be a nonempty 1x1xHxW tensor")
        if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
            raise ValueError("mask occupancy must be finite and in [0, 1]")
        if not mask.any():
            return {"class_id": 3, "label": "non-ai", "confidence": None,
                    "probabilities": None, "empty_view": True}
        embeddings = pool_features(feature_maps, mask).to(self.device)
        image = roi_input(rgb_roi, mask[0, 0].detach().cpu().numpy()).unsqueeze(0).to(self.device)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            logits = self.model(image, embeddings)
        if logits.shape != (1, len(self.classes)) or not torch.isfinite(logits).all():
            raise RuntimeError("Edit-source model returned an invalid prediction")
        probabilities = logits.float().softmax(1)[0]
        index = int(probabilities.argmax().item())
        scores = probabilities.tolist()
        return {"class_id": index, "label": self.classes[index],
                "confidence": scores[index], "probabilities": dict(zip(self.classes, scores)),
                "empty_view": False}
