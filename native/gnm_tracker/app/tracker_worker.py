"""
Dedicated background QThread owning CUDA + TensorRT 11.5 (`GmrTrtEngine` or `GlrTrtEngine`),
`FaceRoiTracker`, `OpenXRExpressionMapper`, and `OpenXRSignalPostprocessor`.

Strict CUDA thread affinity: all TensorRT/CUDA creation, inference, hot-swap,
and teardown happen exclusively inside `run()`.

Failures do not end the thread. A missing camera, a failed engine swap or an inference error
is reported through `error_occurred`; the worker then keeps what still works and waits for
another engine or source, or for `request_retry()`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from .face_roi import FaceRoiTracker
from .imageio import read_image_bgr
from .openxr_mapper import OPENXR_BLENDSHAPE_COUNT, OpenXRExpressionMapper, OpenXRSignalPostprocessor
from .paths import default_mapper_path
from .trt_glr import GlrTrtEngine
from .trt_gmr import GmrTrtEngine

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# No frame from an open camera for this long means it was unplugged or taken over.
CAMERA_STALL_SEC = 3.0
CAMERA_FIRST_FRAME_SEC = 8.0
# Waits before each attempt to reopen a lost camera; after the last one the user must retry.
CAMERA_RETRY_DELAYS_SEC = (0.5, 1.0, 2.0, 4.0, 8.0)


def _is_glr_engine(engine_path: Path) -> bool:
    return "glr" in engine_path.name.lower()


def _fourcc_to_str(val: float) -> str:
    code = int(val)
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    s = "".join(c if 32 <= ord(c) < 127 else "?" for c in chars).strip()
    return s or "?"


class _AsyncCameraReader:
    """Background reader thread so webcam `cap.read()` overlaps with TensorRT inference."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._cond = threading.Condition()
        self._stop = False
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._cam_fps = 0.0
        self._last_frame_t = 0.0
        self._opened_t = time.perf_counter()
        self.stalled = False

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fourcc = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        self.mode_info = f"{w}x{h} {fourcc} @{fps:.0f}"

        self._thread = threading.Thread(target=self._loop, name="AsyncCameraReader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while True:
                with self._cond:
                    if self._stop:
                        break
                ok, bgr = self._cap.read()
                if not ok or bgr is None:
                    time.sleep(0.005)
                    continue
                now = time.perf_counter()
                with self._cond:
                    if self._last_frame_t > 0.0:
                        dt = max(1e-4, now - self._last_frame_t)
                        inst = 1.0 / dt
                        self._cam_fps = inst if self._cam_fps == 0.0 else (self._cam_fps * 0.85 + inst * 0.15)
                    self._last_frame_t = now
                    self._frame = bgr
                    self._seq += 1
                    self._cond.notify_all()
        finally:
            self._cap.release()

    def read_latest(self, last_seq: int, timeout: float = 0.1) -> tuple[np.ndarray | None, int, float, float]:
        t0 = time.perf_counter()
        with self._cond:
            if self._seq == last_seq and not self._stop:
                self._cond.wait(timeout=timeout)
            frame = self._frame
            seq = self._seq
            cam_fps = self._cam_fps
            last_frame_t = self._last_frame_t
        now = time.perf_counter()
        wait_ms = (now - t0) * 1000.0
        if last_frame_t > 0.0:
            self.stalled = now - last_frame_t > CAMERA_STALL_SEC
        else:
            self.stalled = now - self._opened_t > CAMERA_FIRST_FRAME_SEC
        if seq == last_seq or frame is None:
            return None, last_seq, wait_ms, cam_fps
        return frame, seq, wait_ms, cam_fps

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=1.5)


@dataclass
class TrackingPacket:
    """One processed frame. With `valid=False` no face was found and all tracking values are zero."""

    valid: bool
    openxr_weights: np.ndarray  # (68,) float32
    expression_383: np.ndarray  # (383,) float32
    identity_253: np.ndarray | None  # (253,) float32 for GMR, None for GLR
    head_rotvec: np.ndarray  # (3,) float32
    left_eye_rotvec: np.ndarray  # (3,) float32
    right_eye_rotvec: np.ndarray  # (3,) float32
    infer_ms: float
    map_ms: float
    roi_ms: float
    fit_ms: float
    cap_ms: float
    cam_fps: float
    tracker_fps: float
    vram_used_mb: float
    vram_total_mb: float
    engine_name: str
    roi_backend: str
    is_glr: bool
    static_image: bool


class _CameraLost(RuntimeError):
    """The open camera stopped delivering frames."""


class _SourceFailed(RuntimeError):
    """The open video cannot be read any further."""


class _Source:
    """An open webcam, video file or still image."""

    def __init__(self, src: str | int) -> None:
        self.src = src
        self.cap: cv2.VideoCapture | None = None
        self.reader: _AsyncCameraReader | None = None
        self.image: np.ndarray | None = None
        self._last_seq = 0

        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open webcam device {src}")
            # Request MJPG before dimensions/FPS so DirectShow unlocks high-FPS modes
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.reader = _AsyncCameraReader(cap)
            return

        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"Input source not found: {p}")
        if p.suffix.lower() in IMAGE_SUFFIXES:
            self.image = read_image_bgr(p)
            return
        self.cap = cv2.VideoCapture(str(p))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {p}")

    @property
    def is_static(self) -> bool:
        return self.image is not None

    def read(self) -> tuple[np.ndarray | None, float, float]:
        """
        Return (frame or None if no new one yet, wait ms, camera FPS).

        Raises `_CameraLost` when a camera went silent, `_SourceFailed` when a video cannot be decoded.
        """
        if self.image is not None:
            return self.image, 0.0, 0.0
        if self.reader is not None:
            bgr, self._last_seq, wait_ms, cam_fps = self.reader.read_latest(self._last_seq, timeout=0.1)
            if bgr is None and self.reader.stalled:
                raise _CameraLost(f"Webcam {self.src} stopped sending frames")
            return bgr, wait_ms, cam_fps

        assert self.cap is not None
        t0 = time.perf_counter()
        ok, bgr = self.cap.read()
        if not ok or bgr is None:  # end of file: loop
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                raise _SourceFailed(f"No readable frames in {Path(str(self.src)).name}")
        return bgr, (time.perf_counter() - t0) * 1000.0, 0.0

    def close(self) -> None:
        if self.reader is not None:
            self.reader.stop()
            self.reader = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class TrackerWorker(QThread):
    frame_ready = Signal(object)  # TrackingPacket
    preview_ready = Signal(np.ndarray)  # RGB uint8 (H, W, 3) contiguous with ROI box / landmarks drawn
    status_changed = Signal(str)
    error_occurred = Signal(str)
    engine_active = Signal(str)  # path of the loaded engine, "" when none is loaded
    source_active = Signal(object)  # the open source (str | int), None when none is open

    def __init__(
        self,
        engine_path: Path,
        source: str | int = 0,
        gnm_data_dir: str | Path | None = None,
        mapper_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._pending_engine: Path | None = Path(engine_path)
        self._pending_source: str | int | None = source
        self._pending_retry = False
        self._mapper_path = mapper_path or default_mapper_path()
        self._gnm_data_dir = gnm_data_dir

        # Owned by run()
        self._engine: GmrTrtEngine | GlrTrtEngine | None = None
        self._src: _Source | None = None
        self._roi: FaceRoiTracker | None = None
        self._mapper: OpenXRExpressionMapper | None = None
        self._post = OpenXRSignalPostprocessor()
        self._wanted_engine = Path(engine_path)
        self._wanted_source: str | int = source
        self._engine_error = ""
        self._source_error = ""
        self._camera_attempt = 0
        self._camera_retry_at: float | None = None
        self._had_face = False
        self._static_done = False
        self._last_view: tuple[bool, bool, bool] | None = None
        self._last_loop_t = time.perf_counter()
        self._last_preview_t = 0.0

        self._postprocess_enabled = True
        self._smoothing_alpha = 0.25
        self._mirror_preview = True
        self._want_zero = False
        self._want_reset_zero = False
        self._emit_preview = True

        self.frames_processed = 0
        self.avg_fps = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    def request_engine_swap(self, engine_path: Path) -> None:
        with self._lock:
            self._pending_engine = Path(engine_path)

    def request_retry(self) -> None:
        """Try again to load whatever is missing (engine, detector, mapper or source)."""
        with self._lock:
            self._pending_retry = True

    def request_source(self, source: str | int) -> None:
        with self._lock:
            self._pending_source = source

    def set_postprocess(self, enabled: bool) -> None:
        with self._lock:
            self._postprocess_enabled = bool(enabled)

    def set_smoothing(self, alpha: float) -> None:
        with self._lock:
            self._smoothing_alpha = float(alpha)

    def set_mirror_preview(self, mirror: bool) -> None:
        with self._lock:
            self._mirror_preview = bool(mirror)

    def set_emit_preview(self, enabled: bool) -> None:
        with self._lock:
            self._emit_preview = bool(enabled)

    def zero_pose(self) -> None:
        with self._lock:
            self._want_zero = True

    def clear_zero_pose(self) -> None:
        with self._lock:
            self._want_reset_zero = True

    def _create_engine(self, engine_path: Path) -> GmrTrtEngine | GlrTrtEngine:
        assert self._roi is not None
        if _is_glr_engine(engine_path):
            engine: GmrTrtEngine | GlrTrtEngine = GlrTrtEngine(engine_path, self._gnm_data_dir)
            self._roi.set_roi_config(448, "constant")
        else:
            engine = GmrTrtEngine(engine_path)
            self._roi.set_roi_config(252, "replicate")
        return engine

    def _emit_state(self) -> None:
        """Report "Running", or else the error that keeps the tracker from running."""
        if self._engine is None or self._src is None or self._roi is None:
            if self._engine is None and self._engine_error:
                self.error_occurred.emit(self._engine_error)
            elif self._src is None and self._source_error:
                self.error_occurred.emit(self._source_error)
            return
        kind = "GLR · 729 pts" if isinstance(self._engine, GlrTrtEngine) else "GMR · Direct 3D"
        cam_txt = f" · Cam: {self._src.reader.mode_info}" if self._src.reader is not None else ""
        self.status_changed.emit(
            f"Running · {self._engine.engine_path.name} ({kind}) · ROI: {self._roi.backend}{cam_txt}"
        )

    def _reset_tracking(self, keep_neutral: bool) -> None:
        if self._roi is not None:
            self._roi.reset()
        self._post.reset()
        if self._engine is not None:
            self._engine.reset_tracker(keep_neutral=keep_neutral)
        self._had_face = False
        self._static_done = False

    # ---- Engine -----------------------------------------------------------------------------

    def _ensure_pipeline(self) -> None:
        if self._mapper is None:
            if not self._mapper_path.exists():
                raise FileNotFoundError(
                    f"Missing OpenXR mapper at {self._mapper_path}. Run native/scripts/download_assets.py."
                )
            self._mapper = OpenXRExpressionMapper(self._mapper_path)
        if self._roi is None:
            self._roi = FaceRoiTracker(roi_size=252, expansion_factor=0.2, detect_interval=2)

    def _close_engine(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def _load_engine(self, path: Path) -> None:
        """Load `path`. If that fails while another engine was running, bring that one back."""
        self._wanted_engine = path
        previous: Path | None = None
        neutral = None
        try:
            self._ensure_pipeline()
            if not path.exists():
                raise FileNotFoundError(f"TensorRT engine not found: {path}")
            self.status_changed.emit(f"Loading {path.name}…")
            if self._engine is not None:
                # Free the old engine first: two of them may not fit in GPU memory together.
                previous, neutral = self._engine.engine_path, self._engine.export_neutral()
                self._close_engine()
            self._engine = self._create_engine(path)
        except Exception as exc:
            msg = f"Could not load {path.name}: {exc}"
            if previous is not None and not self._stop_event.is_set():
                try:
                    self.status_changed.emit(f"Restoring {previous.name}…")
                    self._engine = self._create_engine(previous)
                    if neutral is not None:
                        self._engine.import_neutral(neutral)
                except Exception as restore_exc:
                    msg += f" (and {previous.name} could not be restored: {restore_exc})"
            if self._engine is not None:
                self._wanted_engine = self._engine.engine_path
                self.error_occurred.emit(f"{msg} — still using {self._engine.engine_path.name}")
            else:
                self._engine_error = f"{msg}. Press Retry or pick another engine."
                self._emit_state()
        else:
            self._engine_error = ""
            self._emit_state()
        if previous is not None:
            self._roi.reset()  # type: ignore[union-attr]
            self._post.reset()
            self._had_face = False
        self._static_done = False
        self.engine_active.emit(str(self._engine.engine_path) if self._engine is not None else "")

    # ---- Source -----------------------------------------------------------------------------

    def _close_source(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def _open_source(self, src: str | int) -> None:
        """Open `src`. A failed switch leaves the current source running where possible."""
        self._wanted_source = src
        self._camera_retry_at = None
        old = self._src
        if old is not None and isinstance(src, int) and old.reader is not None:
            # A camera can only be opened once, so this one has to go first.
            self._close_source()
            old = None
        self.status_changed.emit("Opening input source…")
        try:
            new = _Source(src)
        except Exception as exc:
            if old is not None:
                self._wanted_source = old.src
                self.error_occurred.emit(f"{exc} — keeping the current input")
            else:
                self._source_error = f"{exc}. Press Retry or pick another input."
                self._emit_no_face()
                self._emit_state()
        else:
            # A neutral pose set on a photo stays for the next photo; anything else is a new session.
            keep_neutral = old is not None and old.is_static and new.is_static
            self._close_source()
            self._src = new
            self._camera_attempt = 0
            self._source_error = ""
            self._reset_tracking(keep_neutral)
            self._emit_state()
        self.source_active.emit(self._src.src if self._src is not None else None)

    def _on_camera_lost(self) -> None:
        self._close_source()
        self._emit_no_face()
        self._schedule_camera_retry()

    def _schedule_camera_retry(self) -> None:
        if self._camera_attempt >= len(CAMERA_RETRY_DELAYS_SEC):
            self._camera_attempt = 0
            self._camera_retry_at = None
            self._source_error = (
                f"Webcam {self._wanted_source} disconnected. Reconnect it and press Retry, or pick another input."
            )
            self.source_active.emit(None)
            self._emit_state()
            return
        delay = CAMERA_RETRY_DELAYS_SEC[self._camera_attempt]
        self._camera_attempt += 1
        self._camera_retry_at = time.perf_counter() + delay
        self.status_changed.emit(
            f"Webcam {self._wanted_source} disconnected · reconnecting in {delay:g} s "
            f"({self._camera_attempt}/{len(CAMERA_RETRY_DELAYS_SEC)})"
        )

    def _reopen_camera(self) -> None:
        self._camera_retry_at = None
        try:
            # Opening can succeed on a dead device, so the attempt count is only cleared by a frame.
            self._src = _Source(self._wanted_source)
        except Exception:
            self._schedule_camera_retry()
        else:
            self._reset_tracking(keep_neutral=True)
            self._emit_state()

    # ---- Main loop --------------------------------------------------------------------------

    @staticmethod
    def _make_preview(
        bgr: np.ndarray,
        bbox: tuple[int, int, int, int] | None,
        crop_rect: tuple[int, int, int, int],
        mirror: bool,
        landmarks_2d: np.ndarray | None = None,
        roi_size: int = 448,
        tongue_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        vis = bgr.copy()
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (80, 235, 195), 2, cv2.LINE_AA)

        # Draw 729-point landmark overlay in GLR mode
        if landmarks_2d is not None:
            cx0, cy0, cw, ch = crop_rect
            sx = cw / float(roi_size)
            sy = ch / float(roi_size)
            px = np.round(cx0 + landmarks_2d[:, 0] * sx).astype(np.int32)
            py = np.round(cy0 + landmarks_2d[:, 1] * sy).astype(np.int32)
            vh, vw = vis.shape[:2]
            ok = (px >= 0) & (px < vw) & (py >= 0) & (py < vh)
            vis[py[ok], px[ok]] = (120, 255, 180)
            if tongue_idx is not None:
                tok = ok[tongue_idx]
                ti = tongue_idx[tok]
                vis[py[ti], px[ti]] = (180, 110, 255)

        if mirror:
            vis = cv2.flip(vis, 1)
        vh, vw = vis.shape[:2]
        target_w = 240
        target_h = max(1, int(round(vh * target_w / max(vw, 1))))
        small = cv2.resize(vis, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    def run(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    if not self._step():
                        self._stop_event.wait(0.05)
                except _CameraLost:
                    self._on_camera_lost()
                except _SourceFailed as exc:
                    self._close_source()
                    self._emit_no_face()
                    self._source_error = f"{exc}. Pick another input."
                    self.source_active.emit(None)
                    self._emit_state()
                except Exception as exc:
                    # Unknown state after a CUDA/inference error: drop the engine, wait for the user.
                    self._close_engine()
                    self.engine_active.emit("")
                    self._emit_no_face()
                    self._engine_error = f"Tracker error: {exc}. Press Retry or pick another engine."
                    self._emit_state()
        finally:
            self._close_source()
            self._close_engine()

    def _step(self) -> bool:
        """Apply pending requests and process one frame. Returns False when there was nothing to do."""
        with self._lock:
            swap_eng, self._pending_engine = self._pending_engine, None
            swap_src, self._pending_source = self._pending_source, None
            retry, self._pending_retry = self._pending_retry, False
            pp_enabled = self._postprocess_enabled
            smooth_alpha = self._smoothing_alpha
            mirror_prev = self._mirror_preview
            emit_prev = self._emit_preview
            want_zero, self._want_zero = self._want_zero, False
            want_reset_zero, self._want_reset_zero = self._want_reset_zero, False

        if retry:
            swap_eng = swap_eng or (self._wanted_engine if self._engine is None else None)
            if swap_src is None and self._src is None:
                swap_src = self._wanted_source
                self._camera_attempt = 0

        # Open the input first: it is quick, while loading an engine takes seconds.
        if swap_src is not None:
            self._open_source(swap_src)
        if self._stop_event.is_set():
            return False
        if swap_eng is not None:
            if self._engine is None or swap_eng.resolve() != self._engine.engine_path.resolve():
                self._load_engine(swap_eng)
        if self._stop_event.is_set():
            return False

        if self._camera_retry_at is not None and time.perf_counter() >= self._camera_retry_at:
            self._reopen_camera()

        engine, src, roi, mapper = self._engine, self._src, self._roi, self._mapper
        if engine is None or src is None or roi is None or mapper is None:
            return False

        if want_zero:
            if engine.calibrate_neutral():
                self._static_done = False
            else:
                self.status_changed.emit("Zero Pose needs a visible face")
        if want_reset_zero:
            engine.clear_neutral()
            self._static_done = False
        view = (pp_enabled, mirror_prev, emit_prev)
        if view != self._last_view:
            self._last_view = view
            self._static_done = False
        if src.is_static and self._static_done:
            return False

        bgr, cap_ms, cam_fps = src.read()
        if bgr is None:
            return True  # read() already waited
        if src.reader is not None:
            self._camera_attempt = 0

        self._process(engine, roi, mapper, src.is_static, bgr, cap_ms, cam_fps, pp_enabled, smooth_alpha, mirror_prev, emit_prev)
        if src.is_static:
            self._static_done = True
        return True

    def _tick_fps(self) -> float:
        now = time.perf_counter()
        inst_fps = 1.0 / max(1e-4, now - self._last_loop_t)
        self._last_loop_t = now
        self.avg_fps = inst_fps if self.avg_fps == 0.0 else (self.avg_fps * 0.85 + inst_fps * 0.15)
        self.frames_processed += 1
        return self.avg_fps

    def _emit_no_face(self, roi_ms: float = 0.0, cap_ms: float = 0.0, cam_fps: float = 0.0, fps: float = 0.0) -> None:
        engine = self._engine
        vram_used_mb, vram_total_mb = engine.vram_mb() if engine is not None else (0.0, 0.0)
        self.frame_ready.emit(
            TrackingPacket(
                valid=False,
                openxr_weights=np.zeros(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32),
                expression_383=np.zeros(383, dtype=np.float32),
                identity_253=None,
                head_rotvec=np.zeros(3, dtype=np.float32),
                left_eye_rotvec=np.zeros(3, dtype=np.float32),
                right_eye_rotvec=np.zeros(3, dtype=np.float32),
                infer_ms=0.0,
                map_ms=0.0,
                roi_ms=roi_ms,
                fit_ms=0.0,
                cap_ms=cap_ms,
                cam_fps=cam_fps,
                tracker_fps=fps,
                vram_used_mb=vram_used_mb,
                vram_total_mb=vram_total_mb,
                engine_name=engine.engine_path.name if engine is not None else "",
                roi_backend=self._roi.backend if self._roi is not None else "",
                is_glr=isinstance(engine, GlrTrtEngine),
                static_image=self._src is not None and self._src.is_static,
            )
        )

    def _process(
        self,
        engine: GmrTrtEngine | GlrTrtEngine,
        roi: FaceRoiTracker,
        mapper: OpenXRExpressionMapper,
        is_static: bool,
        bgr: np.ndarray,
        cap_ms: float,
        cam_fps: float,
        pp_enabled: bool,
        smooth_alpha: float,
        mirror_prev: bool,
        emit_prev: bool,
    ) -> None:
        t_roi = time.perf_counter()
        crop_u8, bbox = roi.crop(bgr, static_image=is_static)
        roi_ms = (time.perf_counter() - t_roi) * 1000.0

        lm2d: np.ndarray | None = None
        tongue_idx: np.ndarray | None = None
        if crop_u8 is None or bbox is None:
            if self._had_face:
                # Whoever appears next may be someone else: drop face shape and filters.
                engine.notify_tracking_lost()
                self._post.reset()
                self._had_face = False
            self._emit_no_face(roi_ms, cap_ms, cam_fps, self._tick_fps())
        else:
            self._had_face = True
            pred = engine.infer(
                crop_u8, static_image=is_static, crop_rect=bbox, image_size=(bgr.shape[1], bgr.shape[0])
            )
            is_glr = isinstance(engine, GlrTrtEngine)
            raw_oxr, map_ms = mapper.map(pred.expression_383)
            final_oxr = self._post.process(
                raw_oxr,
                pred.left_eye_rotvec,
                pred.right_eye_rotvec,
                enabled=pp_enabled,
                smoothing_alpha=smooth_alpha,
                static_image=is_static,
            )
            if is_glr:
                lm2d = pred.landmarks_2d  # type: ignore[union-attr]
                tongue_idx = engine.model.tongue  # type: ignore[union-attr]
            self.frame_ready.emit(
                TrackingPacket(
                    valid=True,
                    openxr_weights=final_oxr,
                    expression_383=pred.expression_383,
                    identity_253=None if is_glr else pred.identity_253,  # type: ignore[union-attr]
                    head_rotvec=pred.head_rotvec,
                    left_eye_rotvec=pred.left_eye_rotvec,
                    right_eye_rotvec=pred.right_eye_rotvec,
                    infer_ms=pred.infer_ms,
                    map_ms=map_ms,
                    roi_ms=roi_ms,
                    fit_ms=pred.fit_ms if is_glr else 0.0,  # type: ignore[union-attr]
                    cap_ms=cap_ms,
                    cam_fps=cam_fps,
                    tracker_fps=self._tick_fps(),
                    vram_used_mb=pred.vram_used_mb,
                    vram_total_mb=pred.vram_total_mb,
                    engine_name=engine.engine_path.name,
                    roi_backend=roi.backend,
                    is_glr=is_glr,
                    static_image=is_static,
                )
            )

        now = time.perf_counter()
        if emit_prev and (is_static or (now - self._last_preview_t) >= 0.033):
            self._last_preview_t = now
            self.preview_ready.emit(
                self._make_preview(
                    bgr,
                    bbox,
                    roi.last_crop_rect,
                    mirror_prev,
                    landmarks_2d=lm2d,
                    roi_size=roi.roi_size,
                    tongue_idx=tongue_idx,
                )
            )
