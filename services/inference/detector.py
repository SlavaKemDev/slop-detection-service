"""Frozen R480x A/B segmentation, empty-mask fill and B-feature attribution."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from .prepare_model import sha256

MIN_FINAL_AREA_FRACTION = 0.01


@dataclass(frozen=True)
class Prediction:
    mask: np.ndarray
    inference_ms: float
    roi: tuple[int, int, int, int] | None = None
    edit_source: dict | None = None


class Detector:
    def __init__(self, checkpoint: Path, device: str = "auto", classifier_checkpoint: Path | None = None,
                 capture_features: bool = False):
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("DEVICE must be auto, cpu, cuda or mps")
        available = {"cpu": True, "cuda": torch.cuda.is_available(),
                     "mps": torch.backends.mps.is_available()}
        self.device = next(name for name in ("cuda", "mps", "cpu") if available[name]) if device == "auto" else device
        if not available[self.device]:
            raise RuntimeError(f"Requested device {self.device} is unavailable")

        checkpoint = Path(checkpoint)
        manifest = json.loads((checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
        self.model_name = manifest["selected_run"]
        self.policy = manifest["policy"]
        if (self.model_name != "roi_soup_r480x_fill_nogate" or self.policy != dict(
                select="mass", fuse="replace", mask_t=0.60, mask_t_out=0.75, cls_t=0.0, fill_k=0.0099)):
            raise ValueError("Unsupported model release or ROI policy")
        if manifest.get("postprocessing") != dict(minimum_area_fraction=MIN_FINAL_AREA_FRACTION, below_minimum="empty"):
            raise ValueError("Unsupported final-mask postprocessing")

        self.checkpoint_sha256 = {}
        self.edit_source_checkpoint_sha256 = None
        self.edit_source_model_name = None
        self.edit_source_classes = []
        paths = {"A": checkpoint, "B": checkpoint.parent / "B.pth"}
        expected_checkpoints = manifest["checkpoints"].copy()
        if classifier_checkpoint is not None:
            classifier_checkpoint = Path(classifier_checkpoint)
            classifier = json.loads((classifier_checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
            if (classifier["segmenter_release"] != self.model_name
                    or classifier.get("detector_sha256") != expected_checkpoints["B"]["sha256"]
                    or classifier.get("roi_size") != 352
                    or classifier.get("segmenter_manifest_sha256") != sha256(checkpoint.parent / "manifest.json")):
                raise ValueError("Edit-source checkpoint was trained with a different segmenter")
            self.edit_source_model_name = classifier["selected_run"]
            paths["edit_source"] = classifier_checkpoint
            expected_checkpoints["edit_source"] = classifier["checkpoint"]
        # Verify every artifact before any is allowed to reach pickle loading.
        for name, path in paths.items():
            expected = expected_checkpoints[name]
            filename = "best.joblib" if name == "edit_source" else f"{name}.pth"
            digest = sha256(path)
            if (expected["name"] != filename or path.name != expected["name"]
                    or path.stat().st_size != expected["bytes"] or digest != expected["sha256"]
                    or expected.get("weight_source") != ("sklearn" if name == "edit_source" else "ema")):
                raise ValueError(f"Checkpoint {name} does not match the trusted release manifest")
            if name == "edit_source":
                self.edit_source_checkpoint_sha256 = digest
            else:
                self.checkpoint_sha256[name] = digest

        from aic.model import build_model
        from aic.roi import GraphedSegmenter

        models = {}
        self.feature_segmenter = None
        for name, path in paths.items():
            if name == "edit_source":
                continue
            size = 480 if name == "A" else 352
            saved_checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            saved = saved_checkpoint["args"]
            architecture = dict(encoder="tu-maxvit_tiny_tf_512.in1k", decoder="unet", size=size,
                                img_size=size, architecture="combined", input_unshuffle=1,
                                no_forensic_stem=False, forensic_activation="abs",
                                no_decoder_attention=True, no_deep_supervision=False,
                                classifier_mode="encoder", image_classifier=True)
            if (any(type(saved.get(key)) is not type(value) or saved[key] != value
                    for key, value in architecture.items())
                    or saved.get("decoder_channels") not in ([128, 64, 32, 16, 8], (128, 64, 32, 16, 8))
                    or not saved_checkpoint.get("ema")):
                raise ValueError(f"Checkpoint {name} architecture or EMA differs from the selected release")
            model = build_model(
                encoder=saved["encoder"], decoder=saved["decoder"], encoder_weights=None,
                use_forensic_stem=True, decoder_channels=tuple(saved["decoder_channels"]),
                decoder_attention=None, deep_supervision=True, img_size=size,
                drop_path_rate=saved.get("drop_path", 0.0), forensic_activation="abs",
                classifier_mode="encoder", mask_evidence_fraction=saved.get("mask_evidence_fraction", 0.005),
                input_unshuffle=1)
            model.load_state_dict(saved_checkpoint["ema"], strict=True)
            model = model.to(self.device).eval()
            if name == "B" and (capture_features or classifier_checkpoint is not None):
                from .edit_source import FeatureSegmenter

                self.feature_segmenter = FeatureSegmenter(model).eval()
                model = self.feature_segmenter
            if self.device == "cuda":
                model = GraphedSegmenter(model.to(memory_format=torch.channels_last), size)
            models[name] = model
        self.model_a, self.model_b = models["A"], models["B"]
        self.edit_source_classifier = None
        if classifier_checkpoint is not None:
            from .edit_source import EditSourceClassifier

            self.edit_source_classifier = EditSourceClassifier(
                classifier_checkpoint, self.device, self.checkpoint_sha256["B"])
            self.edit_source_classes = list(self.edit_source_classifier.classes)
        self.precision = "float16" if self.device == "cuda" else "float32"

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        from aic.roi import mask_from

        started = perf_counter()
        rgb = np.asarray(image.convert("RGB"))
        probability, covered = self._roi_probability(rgb)
        selected = mask_from(probability, covered, self.policy["mask_t"], self.policy["mask_t_out"])
        # Archive fill_k=0.0099 is always discarded by this requested production rule.
        if float(selected.mean()) < MIN_FINAL_AREA_FRACTION:
            selected = np.zeros_like(selected)
        roi = self._roi_box(covered)
        edit_source = None
        if self.edit_source_classifier is not None and not selected.any():
            edit_source = {"class_id": None, "label": "non-ai", "confidence": None,
                           "probabilities": None, "empty_view": True}
        elif self.edit_source_classifier is not None:
            feature_maps = None
            rgb_roi = None
            occupancy = torch.zeros((1, 1, 1, 1), device=self.device)
            if roi is not None:
                x, y, width, height = roi
                occupancy = torch.from_numpy(np.ascontiguousarray(
                    selected[y:y + height, x:x + width][None, None])).to(self.device, dtype=torch.float32)
                feature_maps = self.feature_segmenter.feature_maps
                rgb_roi = rgb[y:y + height, x:x + width]
            edit_source = self.edit_source_classifier.predict(feature_maps, occupancy, rgb_roi)
        return Prediction(selected.astype(np.uint8) * 255, (perf_counter() - started) * 1000, roi,
                          edit_source)

    @staticmethod
    def _roi_box(covered: np.ndarray) -> tuple[int, int, int, int] | None:
        rows = np.flatnonzero(covered.any(axis=1))
        if not rows.size:
            return None
        columns = np.flatnonzero(covered.any(axis=0))
        return (int(columns[0]), int(rows[0]), int(columns[-1] - columns[0] + 1),
                int(rows[-1] - rows[0] + 1))

    def _roi_probability(self, rgb: np.ndarray):
        from aic.roi import _run, roi_predict

        height, width = rgb.shape[:2]
        if min(height, width) < 352:
            # No native B crop fits; also avoid the original ROI helper's zero-size 1/8 map.
            pa, cls_a = _run(self.model_a, cv2.resize(rgb, (480, 480), interpolation=cv2.INTER_CUBIC))
            roi = cv2.resize(pa, (width, height), interpolation=cv2.INTER_LINEAR)
            covered, cls_b = np.zeros((height, width), dtype=bool), []
        else:
            pa, roi, cls_a, cls_b, covered = roi_predict(
                rgb, self.model_a, 480, [(self.model_b, 352)], cv2.INTER_CUBIC,
                select=self.policy["select"], fuse=self.policy["fuse"])
        if (not np.isfinite(pa).all() or not np.isfinite(roi).all()
                or not np.isfinite([cls_a, *cls_b]).all()):
            raise RuntimeError("Model returned a non-finite prediction")
        return roi, covered
