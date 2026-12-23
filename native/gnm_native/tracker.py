"""
High-level headless `GnmTrtTracker` mirroring `GnmTracker` in `gnm-js/core`.

Zero PySide6 / ModernGL dependencies: accepts OpenCV BGR/RGB NumPy arrays,
PIL Images, image file paths, webcams, or video files and returns canonical
68-channel OpenXR blendshapes, 383-dim PCA expressions, optional 253-dim
identity, 3D head/eye pose, and (in GLR mode) 729 dense landmarks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import cv2
import numpy as np
from PIL import Image

from app.face_roi import FaceRoiTracker, default_yunet_path
from app.openxr_mapper import (
    OPENXR_EXPRESSION_NAMES,
    OpenXRExpressionMapper,
    OpenXRSignalPostprocessor,
)
from app.trt_glr import GlrTrtEngine
from app.trt_gmr import GmrTrtEngine, discover_engines
from app.trt_runtime import default_mapper_path

TrackerMode = Literal["auto", "gmr", "glr"]
ActiveMode = Literal["gmr", "glr"]
TrackableImage = np.ndarray | Image.Image | str | Path


def openxr_weights_to_dict(weights: np.ndarray) -> dict[str, float]:
    """Convert a 68-element OpenXR blendshape vector into a `{name: float}` dict."""
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    return {name: float(arr[i]) for i, name in enumerate(OPENXR_EXPRESSION_NAMES)}


@dataclass
class TrackingFrame:
    """Canonical per-frame output from `GnmTrtTracker.predict()` / `stream()`."""

    valid: bool
    mode: ActiveMode
    openxr_weights: np.ndarray  # (68,) float32
    expression_383: np.ndarray  # (383,) float32
    identity_253: np.ndarray | None  # (253,) float32 for GMR, None for GLR
    head_rotvec: np.ndarray  # (3,) float32 Y-up radians
    left_eye_rotvec: np.ndarray  # (3,) float32 radians
    right_eye_rotvec: np.ndarray  # (3,) float32 radians
    translation: np.ndarray  # (3,) float32
    landmarks_2d: np.ndarray | None  # (729, 2) in 448x448 ROI pixels (GLR only)
    bbox_xywh: tuple[int, int, int, int] | None
    infer_ms: float
    roi_ms: float
    fit_ms: float
    map_ms: float
    total_ms: float
    vram_used_mb: float
    vram_total_mb: float
    engine_name: str

    def openxr_dict(self) -> dict[str, float]:
        """Return all 68 OpenXR blendshapes as a JSON-friendly dictionary."""
        return openxr_weights_to_dict(self.openxr_weights)


def _default_gnm_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "public" / "data"


def _is_glr_engine(engine_path: Path) -> bool:
    return "glr" in engine_path.name.lower()


def _select_engine(mode: TrackerMode, engine: str | Path | None) -> Path:
    if engine is not None:
        ep = Path(engine)
        if not ep.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {ep}")
        return ep

    found = discover_engines()
    if mode == "gmr":
        found = [p for p in found if not _is_glr_engine(p)]
    elif mode == "glr":
        found = [p for p in found if _is_glr_engine(p)]

    if not found:
        raise FileNotFoundError(
            f"No TensorRT .engine found for mode='{mode}'. "
            "Build engines first via native/scripts/ (see native/README.md) or pass engine=<path>."
        )
    return found[0]


def _coerce_bgr(image: TrackableImage, color_order: Literal["bgr", "rgb"]) -> np.ndarray:
    if isinstance(image, (str, Path)):
        p = Path(image)
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {p}")
        return bgr

    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 image array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[2] == 4:
        code = cv2.COLOR_RGBA2BGR if color_order == "rgb" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(arr, code)
    if color_order == "rgb":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


class GnmTrtTracker:
    """
    Headless TensorRT 11.5 face, gaze & tongue tracker.

    Must be created, called, and closed on the same thread (CUDA affinity).
    Supports `with GnmTrtTracker(...) as tracker:` for automatic GPU cleanup.
    """

    def __init__(
        self,
        *,
        mode: TrackerMode = "auto",
        engine: str | Path | None = None,
        gnm_data_dir: str | Path | None = None,
        mapper_path: str | Path | None = None,
        yunet_path: str | Path | None = None,
        postprocess: bool = True,
        smoothing: float = 0.25,
        detect_interval: int = 2,
    ) -> None:
        self._gnm_data_dir = Path(gnm_data_dir) if gnm_data_dir is not None else _default_gnm_data_dir()
        self._mapper_path = Path(mapper_path) if mapper_path is not None else default_mapper_path()
        if not self._mapper_path.exists():
            raise FileNotFoundError(
                f"OpenXR mapper not found at {self._mapper_path}. Run native/scripts/download_assets.py."
            )

        self.postprocess = bool(postprocess)
        self.smoothing = float(smoothing)

        self._mapper = OpenXRExpressionMapper(self._mapper_path)
        self._post = OpenXRSignalPostprocessor()
        self._roi = FaceRoiTracker(
            roi_size=252,
            expansion_factor=0.2,
            yunet_path=Path(yunet_path) if yunet_path is not None else default_yunet_path(),
            detect_interval=detect_interval,
        )
        self._engine: GmrTrtEngine | GlrTrtEngine | None = None
        self._closed = False
        self._load_engine(_select_engine(mode, engine))

    def _load_engine(self, engine_path: Path) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        if _is_glr_engine(engine_path):
            self._roi.set_roi_config(448, "constant")
            self._engine = GlrTrtEngine(engine_path, self._gnm_data_dir)
        else:
            self._roi.set_roi_config(252, "replicate")
            self._engine = GmrTrtEngine(engine_path)
        self._roi.reset()
        self._post.reset()

    @property
    def mode(self) -> ActiveMode:
        return "glr" if isinstance(self._engine, GlrTrtEngine) else "gmr"

    @property
    def engine_path(self) -> Path:
        if self._engine is None:
            raise RuntimeError("GnmTrtTracker is closed")
        return self._engine.engine_path

    def set_engine(self, engine: str | Path) -> None:
        """Hot-swap to another TensorRT `.engine` file on the same CUDA thread."""
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")
        self._load_engine(_select_engine("auto", engine))

    def set_mode(self, mode: ActiveMode) -> None:
        """Hot-swap between the best local `'gmr'` and `'glr'` TensorRT engines."""
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")
        self._load_engine(_select_engine(mode, None))

    def calibrate_neutral(self) -> None:
        """Zero current head and eye pose as neutral."""
        if self._engine is not None:
            self._engine.calibrate_neutral()

    def clear_neutral(self) -> None:
        """Clear neutral pose offset."""
        if self._engine is not None:
            self._engine.clear_neutral()

    def reset(self) -> None:
        """Reset temporal filters, ROI hysteresis, and neutral calibration."""
        self._roi.reset()
        self._post.reset()
        if self._engine is not None:
            self._engine.reset_tracker()

    def predict(
        self,
        image: TrackableImage,
        *,
        static_image: bool = False,
        color_order: Literal["bgr", "rgb"] = "bgr",
    ) -> TrackingFrame:
        """Run end-to-end ROI + TensorRT + OpenXR mapping on one image frame."""
        if self._closed or self._engine is None:
            raise RuntimeError("GnmTrtTracker is closed")

        t_all = time.perf_counter()
        bgr = _coerce_bgr(image, color_order)

        t_roi = time.perf_counter()
        crop_u8, bbox = self._roi.crop(bgr, static_image=static_image)
        roi_ms = (time.perf_counter() - t_roi) * 1000.0

        pred = self._engine.infer(crop_u8, static_image=static_image)
        is_glr = isinstance(self._engine, GlrTrtEngine)
        fit_ms = pred.fit_ms if is_glr else 0.0  # type: ignore[union-attr]

        raw_oxr, map_ms = self._mapper.map(pred.expression_383)
        final_oxr = self._post.process(
            raw_oxr,
            pred.left_eye_rotvec,
            pred.right_eye_rotvec,
            enabled=self.postprocess,
            smoothing_alpha=0.0 if static_image else self.smoothing,
        )
        total_ms = (time.perf_counter() - t_all) * 1000.0

        return TrackingFrame(
            valid=bbox is not None,
            mode="glr" if is_glr else "gmr",
            openxr_weights=final_oxr,
            expression_383=pred.expression_383,
            identity_253=None if is_glr else pred.identity_253,  # type: ignore[union-attr]
            head_rotvec=pred.head_rotvec,
            left_eye_rotvec=pred.left_eye_rotvec,
            right_eye_rotvec=pred.right_eye_rotvec,
            translation=pred.translation,
            landmarks_2d=pred.landmarks_2d if is_glr else None,  # type: ignore[union-attr]
            bbox_xywh=bbox,
            infer_ms=pred.infer_ms,
            roi_ms=roi_ms,
            fit_ms=fit_ms,
            map_ms=map_ms,
            total_ms=total_ms,
            vram_used_mb=pred.vram_used_mb,
            vram_total_mb=pred.vram_total_mb,
            engine_name=self._engine.engine_path.name,
        )

    def stream(
        self,
        source: int | str | Path = 0,
        *,
        max_frames: int | None = None,
        loop_video: bool = False,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
    ) -> Iterator[TrackingFrame]:
        """Yield `TrackingFrame`s continuously from a webcam index (`int`) or video file."""
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")

        is_cam = isinstance(source, int)
        if is_cam:
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open webcam device {source}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            p = Path(source)
            if not p.exists():
                raise FileNotFoundError(f"Video source not found: {p}")
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {p}")

        self.reset()
        count = 0
        try:
            while max_frames is None or count < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    if not is_cam and loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                count += 1
                yield self.predict(bgr, static_image=False, color_order="bgr")
        finally:
            cap.release()

    def close(self) -> None:
        """Free GPU device buffers and CUDA stream."""
        if self._closed:
            return
        self._closed = True
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def __enter__(self) -> GnmTrtTracker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
