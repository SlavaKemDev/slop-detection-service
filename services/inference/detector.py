"""Frozen soup_sel weights: competition ROI inference or overlapping native tiles."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class Prediction:
    mask: np.ndarray
    inference_ms: float


class Detector:
    def __init__(self, checkpoint: Path, device: str = "auto"):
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
        if (self.model_name != "roi_soup_sel_nogate" or self.policy != dict(
                select="mass", fuse="replace", mask_t=0.65, mask_t_out=0.55, cls_t=0.0)):
            raise ValueError("Unsupported model release or ROI policy")

        self.checkpoint_sha256 = {}
        paths = {"A": checkpoint, "B": checkpoint.parent / "B.pth"}
        # Verify both artifacts before either is allowed to reach pickle loading.
        for name, path in paths.items():
            expected = manifest["checkpoints"][name]
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if (expected["name"] != f"{name}.pth" or path.name != expected["name"]
                    or path.stat().st_size != expected["bytes"] or digest != expected["sha256"]
                    or expected.get("weight_source") != "ema"):
                raise ValueError(f"Checkpoint {name} does not match the trusted release manifest")
            self.checkpoint_sha256[name] = digest

        from aic.model import build_model
        from aic.roi import GraphedSegmenter

        models = []
        for name, size in (("A", 448), ("B", 384)):
            saved_checkpoint = torch.load(paths[name], map_location="cpu", mmap=True, weights_only=False)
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
            if self.device == "cuda":
                model = GraphedSegmenter(model.to(memory_format=torch.channels_last), size)
            models.append(model)
        self.model_a, self.model_b = models
        self.precision = "float16" if self.device == "cuda" else "float32"

    @torch.inference_mode()
    def predict(self, image: Image.Image, mode: str = "normal", progress=None, cancelled=None) -> Prediction:
        if mode not in {"normal", "advanced"}:
            raise ValueError("Mode must be normal or advanced")
        started = perf_counter()
        rgb = np.asarray(image.convert("RGB"))
        if mode == "advanced":
            selected = self._predict_advanced(rgb, progress, cancelled)
        else:
            selected = self._predict_normal(rgb)
        return Prediction(selected.astype(np.uint8) * 255, (perf_counter() - started) * 1000)

    def _predict_normal(self, rgb: np.ndarray) -> np.ndarray:
        from aic.roi import mask_from

        roi, covered = self._roi_probability(rgb)
        return mask_from(roi, covered, self.policy["mask_t"], self.policy["mask_t_out"])

    def _roi_probability(self, rgb: np.ndarray):
        from aic.roi import _run, roi_predict

        height, width = rgb.shape[:2]
        if min(height, width) < 384:
            # No native B crop fits; also avoid the original ROI helper's zero-size 1/8 map.
            pa, cls_a = _run(self.model_a, cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_CUBIC))
            roi = cv2.resize(pa, (width, height), interpolation=cv2.INTER_LINEAR)
            covered, cls_b = np.zeros((height, width), dtype=bool), []
        else:
            pa, roi, cls_a, cls_b, covered = roi_predict(
                rgb, self.model_a, 448, [(self.model_b, 384)], cv2.INTER_CUBIC,
                select=self.policy["select"], fuse=self.policy["fuse"])
        if (not np.isfinite(pa).all() or not np.isfinite(roi).all()
                or not np.isfinite([cls_a, *cls_b]).all()):
            raise RuntimeError("Model returned a non-finite prediction")
        return roi, covered

    def _predict_advanced(self, rgb: np.ndarray, progress, cancelled) -> np.ndarray:
        from aic.roi import _run

        height, width = rgb.shape[:2]
        size, stride = 384, 192
        padded = cv2.copyMakeBorder(rgb, 0, max(0, size - height), 0, max(0, size - width),
                                    borderType=cv2.BORDER_REFLECT_101)

        def positions(length):
            stops = list(range(0, length - size + 1, stride))
            if stops[-1] != length - size:
                stops.append(length - size)
            return stops

        ys, xs = positions(padded.shape[0]), positions(padded.shape[1])
        tiles = [(y, x) for y in ys for x in xs]
        if cancelled is not None and cancelled():
            raise InterruptedError("Analysis cancelled")
        selected_tile, selected_probability = None, None
        if min(height, width) >= size:
            roi, covered = self._roi_probability(rgb)
            rows, columns = np.nonzero(covered)
            y, x = int(rows.min()), int(columns.min())
            selected_tile = (y, x)
            selected_probability = roi[y:y + size, x:x + size]
            tiles = [selected_tile] + [tile for tile in tiles if tile != selected_tile]
        total = len(tiles)
        summed = np.zeros((height, width), dtype=np.float32)
        weights = np.zeros((height, width), dtype=np.float32)
        # Positive raised-cosine weights soften internal crop edges without zero-weight image borders.
        axis = np.hanning(size + 2)[1:-1].astype(np.float32)
        window = axis[:, None] * axis[None, :]
        if progress is not None:
            progress(0, total)
        if cancelled is not None and cancelled():
            raise InterruptedError("Analysis cancelled")
        for completed, (y, x) in enumerate(tiles, 1):
            if cancelled is not None and cancelled():
                raise InterruptedError("Analysis cancelled")
            if (y, x) == selected_tile:
                probability = selected_probability
            else:
                tile = np.ascontiguousarray(padded[y:y + size, x:x + size])
                probability, cls_probability = _run(self.model_b, tile)
                if not np.isfinite(probability).all() or not np.isfinite(cls_probability):
                    raise RuntimeError("Model returned a non-finite prediction")
                probability = cv2.resize(probability, (size, size), interpolation=cv2.INTER_LINEAR)
            h, w = min(size, height - y), min(size, width - x)
            summed[y:y + h, x:x + w] += probability[:h, :w] * window[:h, :w]
            weights[y:y + h, x:x + w] += window[:h, :w]
            if progress is not None:
                progress(completed, total)
        if cancelled is not None and cancelled():
            raise InterruptedError("Analysis cancelled")
        return summed / weights >= self.policy["mask_t"]
