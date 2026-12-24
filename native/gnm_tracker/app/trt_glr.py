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
from .paths import default_cache_root, resolve_gnm_data_dir
from .trt_runtime import TrtBaseRunner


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

    def __init__(self, engine_path: Path, gnm_data_dir: str | Path | None = None) -> None:
        self.model = GnmLandmarkModel(resolve_gnm_data_dir(gnm_data_dir))
        self.fitter = GnmLandmarkFitter(self.model)
        super().__init__(engine_path)

    def calibrate_neutral(self) -> bool:
        return self.fitter.calibrate_neutral()

    def clear_neutral(self) -> None:
        self.fitter.clear_neutral()

    def export_neutral(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return self.fitter.export_neutral()

    def import_neutral(self, neutral: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.fitter.import_neutral(neutral)

    def notify_tracking_lost(self) -> None:
        # Stricter than the web app, which keeps the shape until the next face is seen not to fit.
        self.fitter.forget_face()

    def reset_tracker(self, keep_neutral: bool = False) -> None:
        self.fitter.reset(keep_neutral=keep_neutral)

    def infer(
        self,
        image_u8: np.ndarray,
        static_image: bool = False,
        crop_rect: tuple[int, int, int, int] | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> GlrPrediction:
        """
        Run the network on a 448x448 crop and fit the GNM head to its landmarks.

        `crop_rect` (x, y, side, side) and `image_size` (width, height) place the crop in the
        source image. The fit then uses full-image pixels with the camera centre at the image
        centre, as the web app does. Without them it assumes the crop is the whole image, which
        skews the head angle of a face away from the centre.
        """
        infer_ms = self.execute("image", image_u8)

        coords = self._outputs["landmarks_pixel"][1][0].astype(np.float32, copy=True)  # [729, 2]
        variances = self._outputs["landmarks_variances"][1][0, :, 0].astype(np.float32, copy=True)  # [729]
        sigmas = np.sqrt(np.maximum(variances, 0.0))

        if crop_rect is not None and image_size is not None:
            x, y, side, _ = crop_rect
            scale = side / float(self.roi_size)
            fit_coords = coords * scale + np.array([x, y], dtype=np.float32)
            fit_sigmas = sigmas * scale
            img_w, img_h = image_size
        else:
            fit_coords, fit_sigmas = coords, sigmas
            img_w = img_h = self.roi_size

        fit = self.fitter.fit(
            fit_coords,
            fit_sigmas,
            img_w=float(img_w),
            img_h=float(img_h),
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
