"""
TensorRT 11.5 strongly-typed runtime wrapper for `gmr_head` with CUDA thread affinity,
Y-up head/eye rotation extraction, binocular eye coupling, Zero Pose calibration,
and One-Euro stabilization.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .math3d import OneEuroVec3, mat3_to_rotvec, orthonormalize_mat3
from .paths import default_cache_root
from .trt_runtime import TrtBaseRunner

# OpenCV camera coords (X right, Y down, Z forward) -> GNM Y-up (X right, Y up, Z backward/camera)
_R_CAM_TO_GNM = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def default_gmr_cache_dir() -> Path:
    return default_cache_root() / "gmr_head"


def discover_engines(cache_dir: Path | None = None) -> list[Path]:
    """List available TensorRT `.engine` files across gmr_head & glr_head_large."""
    if cache_dir is not None:
        dirs = [cache_dir]
    else:
        root = default_cache_root()
        dirs = [root / "gmr_head", root / "glr_head_large", root / "glr_head_small"]
    found: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        if not d.exists():
            continue
        for ep in sorted(d.glob("*.engine")):
            rp = ep.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(ep)
    # Sort: FlashAttention GMR first (INT8 then FP16), then GLR (INT8 then FP16), then rest
    found.sort(
        key=lambda p: (
            0 if "gmr" in p.name.lower() else 1,
            0 if "flash" in p.name.lower() else 1,
            0 if "sq_int8" in p.name.lower() else 1,
            p.name.lower(),
        )
    )
    return found


@dataclass
class GmrPrediction:
    expression_383: np.ndarray
    identity_253: np.ndarray
    head_rotvec: np.ndarray
    left_eye_rotvec: np.ndarray
    right_eye_rotvec: np.ndarray
    translation: np.ndarray
    infer_ms: float
    vram_used_mb: float
    vram_total_mb: float


class GmrTrtEngine(TrtBaseRunner):
    """Must be created, called, and closed strictly on the SAME thread (CUDA affinity)."""

    def __init__(self, engine_path: Path) -> None:
        super().__init__(engine_path)

        self._neutral_head_inv: np.ndarray | None = None
        self._neutral_left_eye = np.zeros(3, dtype=np.float32)
        self._neutral_right_eye = np.zeros(3, dtype=np.float32)
        self._eye_baseline_frames = 0
        self._eye_baseline_accum_l = np.zeros(2, dtype=np.float32)
        self._eye_baseline_accum_r = np.zeros(2, dtype=np.float32)
        self._last_world_head = np.eye(3, dtype=np.float32)
        self._last_raw_left_eye = np.zeros(3, dtype=np.float32)
        self._last_raw_right_eye = np.zeros(3, dtype=np.float32)
        self._head_filter = OneEuroVec3(min_cutoff=1.4, beta=3.2, deadband=0.0025)
        self._last_ts: float | None = None
        self._has_pose = False

    def calibrate_neutral(self) -> bool:
        """Use the last inferred pose as neutral. Returns False when there is none yet."""
        if not self._has_pose:
            return False
        self._neutral_head_inv = self._last_world_head.T.copy()
        self._neutral_left_eye = self._last_raw_left_eye.copy()
        self._neutral_right_eye = self._last_raw_right_eye.copy()
        self._eye_baseline_frames = 6
        self._head_filter.reset()
        return True

    def export_neutral(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The deliberately calibrated neutral pose, or None if there is none."""
        if self._neutral_head_inv is None:
            return None
        return self._neutral_head_inv.copy(), self._neutral_left_eye.copy(), self._neutral_right_eye.copy()

    def import_neutral(self, neutral: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self._neutral_head_inv, self._neutral_left_eye, self._neutral_right_eye = (a.copy() for a in neutral)
        self._eye_baseline_frames = 6

    def clear_neutral(self) -> None:
        self._neutral_head_inv = None
        self._neutral_left_eye.fill(0.0)
        self._neutral_right_eye.fill(0.0)
        self._eye_baseline_frames = 0
        self._eye_baseline_accum_l.fill(0.0)
        self._eye_baseline_accum_r.fill(0.0)
        self._head_filter.reset()

    def notify_tracking_lost(self) -> None:
        """Restart the filters when the face left the view. Neutral pose and gaze baseline stay."""
        self._head_filter.reset()
        self._last_ts = None
        self._has_pose = False

    def reset_tracker(self, keep_neutral: bool = False) -> None:
        self.notify_tracking_lost()
        if not keep_neutral or self._neutral_head_inv is None:
            self.clear_neutral()

    def infer(
        self,
        color_image_u8: np.ndarray,
        static_image: bool = False,
        crop_rect: tuple[int, int, int, int] | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> GmrPrediction:
        """`crop_rect` / `image_size` are accepted for parity with `GlrTrtEngine`; GMR predicts from the crop alone."""
        infer_ms = self.execute("color_image", color_image_u8)

        expr = self._outputs["expression.coefficients"][1][0].astype(np.float32, copy=True)
        ident = self._outputs["identity.coefficients"][1][0].astype(np.float32, copy=True)
        rots = self._outputs["rotations.rotmats"][1][0].astype(np.float32, copy=False)
        trans = self._outputs["translation.camera"][1][0].astype(np.float32, copy=True)

        # Convert OpenCV camera root rotation -> Y-up world head orientation
        world_head = orthonormalize_mat3(_R_CAM_TO_GNM @ rots[0] @ rots[1])
        self._last_world_head = world_head

        if self._neutral_head_inv is not None:
            rel_head = world_head @ self._neutral_head_inv
        else:
            rel_head = world_head

        raw_head_rv = mat3_to_rotvec(rel_head)

        now = time.perf_counter()
        if static_image or self._last_ts is None:
            head_rv = raw_head_rv
            self._head_filter.reset()
        else:
            head_rv = self._head_filter.filter(raw_head_rv, now - self._last_ts)
        # A still neither uses nor seeds the live head filter.
        self._last_ts = None if static_image else now

        # Local left/right eye rotations + 80/20 binocular coupling
        l_raw = mat3_to_rotvec(orthonormalize_mat3(rots[2]))
        r_raw = mat3_to_rotvec(orthonormalize_mat3(rots[3]))
        l_coupled = np.array(
            [0.8 * l_raw[0] + 0.2 * r_raw[0], 0.8 * l_raw[1] + 0.2 * r_raw[1], 0.0],
            dtype=np.float32,
        )
        r_coupled = np.array(
            [0.8 * r_raw[0] + 0.2 * l_raw[0], 0.8 * r_raw[1] + 0.2 * l_raw[1], 0.0],
            dtype=np.float32,
        )
        self._last_raw_left_eye = l_coupled
        self._last_raw_right_eye = r_coupled
        self._has_pose = True

        # Automatic 6-frame neutral eye gaze baseline calibration for live streams
        # (mirrors `stabilization_frames=6` in `src/gnm/gnmFitter.ts`)
        if not static_image and self._neutral_head_inv is None and self._eye_baseline_frames < 6:
            self._eye_baseline_frames += 1
            self._eye_baseline_accum_l += l_coupled[:2]
            self._eye_baseline_accum_r += r_coupled[:2]
            inv = 1.0 / float(self._eye_baseline_frames)
            self._neutral_left_eye[:2] = self._eye_baseline_accum_l * inv
            self._neutral_right_eye[:2] = self._eye_baseline_accum_r * inv

        # Stills apply a deliberate neutral pose but never the automatic live-stream baseline
        # (same rule as `GnmLandmarkFitter.fit`).
        if self._neutral_head_inv is not None or not static_image:
            l_eye = l_coupled - self._neutral_left_eye
            r_eye = r_coupled - self._neutral_right_eye
        else:
            l_eye = l_coupled.copy()
            r_eye = r_coupled.copy()

        vram_used_mb, vram_total_mb = self.vram_mb()

        return GmrPrediction(
            expression_383=expr,
            identity_253=ident,
            head_rotvec=head_rv,
            left_eye_rotvec=l_eye,
            right_eye_rotvec=r_eye,
            translation=trans,
            infer_ms=infer_ms,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
        )
