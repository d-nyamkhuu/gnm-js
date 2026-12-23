"""
TensorRT 11.5 strongly-typed runtime wrapper for `glr_head_large` (448x448 -> 729 landmarks
+ per-point variances) paired with our vectorized NumPy `GnmLandmarkFitter`.

Provides the same `infer()` / `calibrate_neutral()` / `clear_neutral()` / `close()`
interface as `GmrTrtEngine` so `TrackerWorker` can hot-swap seamlessly between
`gmr_head` and `glr_head_large`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gnm_fitter import GnmLandmarkFitter, GnmLandmarkModel
from .trt_runtime import TrtBaseRunner, default_cache_root


def default_glr_large_cache_dir() -> Path:
    return default_cache_root() / "glr_head_large"


@dataclass
class GlrPrediction:
    expression_383: np.ndarray
    head_rotvec: np.ndarray
    left_eye_rotvec: np.ndarray
    right_eye_rotvec: np.ndarray
    translation: np.ndarray
    landmarks_2d: np.ndarray  # [729, 2] in 448x448 crop coords
    image_sigmas: np.ndarray  # [729] in 448x448 crop pixels
    infer_ms: float
    fit_ms: float
    vram_used_mb: float
    vram_total_mb: float


class GlrTrtEngine(TrtBaseRunner):
    """Must be created, called, and closed strictly on the SAME thread (CUDA affinity)."""

    roi_size = 448
    padding_mode = "constant"

    def __init__(self, engine_path: Path, gnm_data_dir: Path) -> None:
        self.model = GnmLandmarkModel(gnm_data_dir)
        self.fitter = GnmLandmarkFitter(self.model)
        super().__init__(engine_path)

    def calibrate_neutral(self) -> None:
        self.fitter.calibrate_neutral()

    def clear_neutral(self) -> None:
        self.fitter.clear_neutral()

    def reset_tracker(self) -> None:
        self.fitter.reset()

    def infer(self, image_u8: np.ndarray, static_image: bool = False) -> GlrPrediction:
        infer_ms = self.execute("image", image_u8)

        coords = self._outputs["landmarks_pixel"][1][0].astype(np.float32, copy=True)  # [729, 2]
        variances = self._outputs["landmarks_variances"][1][0, :, 0].astype(np.float32, copy=True)  # [729]
        sigmas = np.sqrt(np.maximum(variances, 0.0))

        if static_image:
            self.fitter.reset()
        fit = self.fitter.fit(
            coords,
            sigmas,
            img_w=float(self.roi_size),
            img_h=float(self.roi_size),
            calibrate_identity=True,
            temporal_smoothness=0.0 if static_image else 0.25,
            static_refine=static_image,
        )

        vram_used_mb, vram_total_mb = self.vram_mb()
        return GlrPrediction(
            expression_383=fit.pca_expression_383,
            head_rotvec=fit.head_rotvec,
            left_eye_rotvec=fit.left_eye_rotvec,
            right_eye_rotvec=fit.right_eye_rotvec,
            translation=fit.translation,
            landmarks_2d=coords,
            image_sigmas=sigmas,
            infer_ms=infer_ms,
            fit_ms=fit.fit_ms,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
        )
