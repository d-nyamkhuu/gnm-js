"""
High-level headless `GnmTrtTracker` mirroring `GnmTracker` in the npm package.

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

from .app.face_roi import FaceRoiTracker, default_yunet_path
from .app.imageio import read_image_bgr
from .app.openxr_mapper import (
    OPENXR_BLENDSHAPE_COUNT,
    OPENXR_EXPRESSION_NAMES,
    OpenXRExpressionMapper,
    OpenXRSignalPostprocessor,
)
from .app.trt_glr import GlrTrtEngine
from .app.trt_gmr import GmrTrtEngine, discover_engines
from .app.paths import default_mapper_path

TrackerMode = Literal["auto", "gmr", "glr"]
ActiveMode = Literal["gmr", "glr"]
TrackableImage = np.ndarray | Image.Image | str | Path


def openxr_weights_to_dict(weights: np.ndarray) -> dict[str, float]:
    """Convert a 68-element OpenXR blendshape vector into a `{name: float}` dict."""
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    return {name: float(arr[i]) for i, name in enumerate(OPENXR_EXPRESSION_NAMES)}


@dataclass
class TrackingFrame:
    """
    Canonical per-frame output from `GnmTrtTracker.predict()` / `stream()`.

    `valid` is False when no face was found. The network is not run then: weights, expression
    and rotations are zero, and `identity_253`, `landmarks_2d` and `bbox_xywh` are None.
    """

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

    @property
    def landmarks_image(self) -> np.ndarray | None:
        """GLR landmarks in source-image pixels, or None (GMR mode or no face)."""
        if self.landmarks_2d is None or self.bbox_xywh is None:
            return None
        x, y, side, _ = self.bbox_xywh
        return self.landmarks_2d * (side / GlrTrtEngine.roi_size) + np.array([x, y], dtype=np.float32)

    def openxr_dict(self) -> dict[str, float]:
        """Return all 68 OpenXR blendshapes as a JSON-friendly dictionary."""
        return openxr_weights_to_dict(self.openxr_weights)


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
        return read_image_bgr(image)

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

    `gnm_data_dir` (GLR only) is the folder with `gnm_v4_landmarks.json` / `.bin`. It defaults
    to `$GNM_DATA_DIR`, then the source checkout, then `<cache root>/gnm_data`.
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
        self._gnm_data_dir = Path(gnm_data_dir) if gnm_data_dir is not None else None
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
        self._had_face = False
        self._load_engine(_select_engine(mode, engine))

    def _create_engine(self, engine_path: Path) -> GmrTrtEngine | GlrTrtEngine:
        if _is_glr_engine(engine_path):
            engine: GmrTrtEngine | GlrTrtEngine = GlrTrtEngine(engine_path, self._gnm_data_dir)
            self._roi.set_roi_config(448, "constant")
        else:
            engine = GmrTrtEngine(engine_path)
            self._roi.set_roi_config(252, "replicate")
        return engine

    def _load_engine(self, engine_path: Path) -> None:
        previous: Path | None = None
        neutral = None
        if self._engine is not None:
            # Free the old engine first: two of them may not fit in GPU memory together.
            previous, neutral = self._engine.engine_path, self._engine.export_neutral()
            self._engine.close()
            self._engine = None
        self._roi.reset()
        self._post.reset()
        try:
            self._engine = self._create_engine(engine_path)
        except Exception as exc:
            if previous is None:
                raise
            try:
                self._engine = self._create_engine(previous)
            except Exception as restore_exc:
                raise RuntimeError(
                    f"Could not load {engine_path.name} ({exc}) nor reload {previous.name} ({restore_exc}). "
                    "Call set_engine() with a working engine."
                ) from exc
            if neutral is not None:
                self._engine.import_neutral(neutral)
            raise RuntimeError(f"Could not load {engine_path.name}: {exc}. Still using {previous.name}.") from exc

    def _require_engine(self) -> GmrTrtEngine | GlrTrtEngine:
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")
        if self._engine is None:
            raise RuntimeError("No TensorRT engine is loaded. Call set_engine() with a working engine.")
        return self._engine

    @property
    def mode(self) -> ActiveMode:
        return "glr" if isinstance(self._engine, GlrTrtEngine) else "gmr"

    @property
    def engine_path(self) -> Path:
        return self._require_engine().engine_path

    def set_engine(self, engine: str | Path) -> None:
        """
        Hot-swap to another TensorRT `.engine` file on the same CUDA thread.

        If it cannot be loaded, the previous engine is loaded again and RuntimeError is raised.
        """
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")
        self._load_engine(_select_engine("auto", engine))

    def set_mode(self, mode: ActiveMode) -> None:
        """Hot-swap between the best local `'gmr'` and `'glr'` TensorRT engines."""
        if self._closed:
            raise RuntimeError("GnmTrtTracker is closed")
        self._load_engine(_select_engine(mode, None))

    def calibrate_neutral(self) -> bool:
        """
        Use the head and eye pose of the last tracked face as neutral, for streams and photos.

        Returns False, changing nothing, when no face has been tracked yet.
        """
        return self._engine.calibrate_neutral() if self._engine is not None else False

    def clear_neutral(self) -> None:
        """Clear neutral pose offset."""
        if self._engine is not None:
            self._engine.clear_neutral()

    def reset(self, *, keep_neutral: bool = False) -> None:
        """Reset temporal filters, face shape, ROI, and (unless `keep_neutral`) the neutral calibration."""
        self._roi.reset()
        self._post.reset()
        if self._engine is not None:
            self._engine.reset_tracker(keep_neutral=keep_neutral)

    def predict(
        self,
        image: TrackableImage,
        *,
        static_image: bool | None = None,
        color_order: Literal["bgr", "rgb"] = "bgr",
    ) -> TrackingFrame:
        """
        Run end-to-end ROI + TensorRT + OpenXR mapping on one image frame.

        `static_image=True` treats the image as an independent photo: no smoothing, and nothing
        carried over from or to other images except a neutral pose set with `calibrate_neutral()`.
        By default file paths are photos and arrays / PIL images are frames of a stream.
        """
        engine = self._require_engine()
        if static_image is None:
            static_image = isinstance(image, (str, Path))

        t_all = time.perf_counter()
        bgr = _coerce_bgr(image, color_order)

        t_roi = time.perf_counter()
        crop_u8, bbox = self._roi.crop(bgr, static_image=static_image)
        roi_ms = (time.perf_counter() - t_roi) * 1000.0

        if crop_u8 is None or bbox is None:
            if not static_image and self._had_face:
                # Whoever appears next may be someone else: drop face shape and filters.
                engine.notify_tracking_lost()
                self._post.reset()
                self._had_face = False
            return self._no_face_frame(engine, roi_ms, (time.perf_counter() - t_all) * 1000.0)
        self._had_face = not static_image

        pred = engine.infer(
            crop_u8, static_image=static_image, crop_rect=bbox, image_size=(bgr.shape[1], bgr.shape[0])
        )
        is_glr = isinstance(engine, GlrTrtEngine)
        fit_ms = pred.fit_ms if is_glr else 0.0  # type: ignore[union-attr]

        raw_oxr, map_ms = self._mapper.map(pred.expression_383)
        final_oxr = self._post.process(
            raw_oxr,
            pred.left_eye_rotvec,
            pred.right_eye_rotvec,
            enabled=self.postprocess,
            smoothing_alpha=self.smoothing,
            static_image=static_image,
        )
        total_ms = (time.perf_counter() - t_all) * 1000.0

        return TrackingFrame(
            valid=True,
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
            engine_name=engine.engine_path.name,
        )

    @staticmethod
    def _no_face_frame(engine: GmrTrtEngine | GlrTrtEngine, roi_ms: float, total_ms: float) -> TrackingFrame:
        vram_used_mb, vram_total_mb = engine.vram_mb()
        return TrackingFrame(
            valid=False,
            mode="glr" if isinstance(engine, GlrTrtEngine) else "gmr",
            openxr_weights=np.zeros(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32),
            expression_383=np.zeros(383, dtype=np.float32),
            identity_253=None,
            head_rotvec=np.zeros(3, dtype=np.float32),
            left_eye_rotvec=np.zeros(3, dtype=np.float32),
            right_eye_rotvec=np.zeros(3, dtype=np.float32),
            translation=np.zeros(3, dtype=np.float32),
            landmarks_2d=None,
            bbox_xywh=None,
            infer_ms=0.0,
            roi_ms=roi_ms,
            fit_ms=0.0,
            map_ms=0.0,
            total_ms=total_ms,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            engine_name=engine.engine_path.name,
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
