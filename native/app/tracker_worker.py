"""
Dedicated background QThread owning CUDA + TensorRT 11.5 (`GmrTrtEngine` or `GlrTrtEngine`),
`FaceRoiTracker`, `OpenXRExpressionMapper`, and `OpenXRSignalPostprocessor`.

Strict CUDA thread affinity: all TensorRT/CUDA creation, inference, hot-swap,
and teardown happen exclusively inside `run()`.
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
from .openxr_mapper import OpenXRExpressionMapper, OpenXRSignalPostprocessor
from .trt_glr import GlrTrtEngine
from .trt_gmr import GmrTrtEngine
from .trt_runtime import default_cache_root


def default_mapper_path() -> Path:
    return default_cache_root() / "openxr_mapper" / "model.tflite"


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
        wait_ms = (time.perf_counter() - t0) * 1000.0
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


class TrackerWorker(QThread):
    frame_ready = Signal(object)  # TrackingPacket
    preview_ready = Signal(np.ndarray)  # RGB uint8 (H, W, 3) contiguous with ROI box / landmarks drawn
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        engine_path: Path,
        source: str | int = 0,
        gnm_data_dir: Path | None = None,
        mapper_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._initial_engine = Path(engine_path)
        self._pending_engine: Path | None = None
        self._pending_source: str | int | None = None
        self._source: str | int = source
        self._mapper_path = mapper_path or default_mapper_path()
        self._gnm_data_dir = gnm_data_dir or (Path(__file__).resolve().parent.parent.parent / "public" / "data")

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

    def _create_engine(self, engine_path: Path, roi: FaceRoiTracker) -> GmrTrtEngine | GlrTrtEngine:
        if _is_glr_engine(engine_path):
            roi.set_roi_config(448, "constant")
            return GlrTrtEngine(engine_path, self._gnm_data_dir)
        roi.set_roi_config(252, "replicate")
        return GmrTrtEngine(engine_path)

    def _status_text(
        self,
        engine: GmrTrtEngine | GlrTrtEngine,
        roi: FaceRoiTracker,
        cam_reader: _AsyncCameraReader | None = None,
    ) -> str:
        kind = "GLR · 729 pts" if isinstance(engine, GlrTrtEngine) else "GMR · Direct 3D"
        cam_txt = f" · Cam: {cam_reader.mode_info}" if cam_reader is not None else ""
        return f"Running · {engine.engine_path.name} ({kind}) · ROI: {roi.backend}{cam_txt}"

    def _open_source(
        self, src: str | int
    ) -> tuple[cv2.VideoCapture | None, _AsyncCameraReader | None, np.ndarray | None, bool]:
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
            reader = _AsyncCameraReader(cap)
            return None, reader, None, False

        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"Input source not found: {p}")
        ext = p.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"Failed to read image: {p}")
            return None, None, img, True

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {p}")
        return cap, None, None, False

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
        engine: GmrTrtEngine | GlrTrtEngine | None = None
        cap: cv2.VideoCapture | None = None
        cam_reader: _AsyncCameraReader | None = None
        last_cam_seq = 0
        static_bgr: np.ndarray | None = None
        is_static = False
        roi = FaceRoiTracker(roi_size=252, expansion_factor=0.2, detect_interval=2)
        post = OpenXRSignalPostprocessor()

        try:
            self.status_changed.emit(f"Loading mapper & {self._initial_engine.name}…")
            if not self._mapper_path.exists():
                raise FileNotFoundError(
                    f"Missing OpenXR mapper at {self._mapper_path}. Run native/scripts/download_assets.py."
                )
            mapper = OpenXRExpressionMapper(self._mapper_path)
            engine = self._create_engine(self._initial_engine, roi)
            cap, cam_reader, static_bgr, is_static = self._open_source(self._source)
            self.status_changed.emit(self._status_text(engine, roi, cam_reader))
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            if engine is not None:
                engine.close()
            if cam_reader is not None:
                cam_reader.stop()
            if cap is not None:
                cap.release()
            return

        ema_fps = 0.0
        last_loop_t = time.perf_counter()
        last_preview_t = 0.0
        static_emitted_once = False
        prev_pp: bool | None = None
        prev_mirror: bool | None = None

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    swap_eng = self._pending_engine
                    self._pending_engine = None
                    swap_src = self._pending_source
                    self._pending_source = None
                    pp_enabled = self._postprocess_enabled
                    smooth_alpha = self._smoothing_alpha
                    mirror_prev = self._mirror_preview
                    emit_prev = self._emit_preview
                    want_zero = self._want_zero
                    self._want_zero = False
                    want_reset_zero = self._want_reset_zero
                    self._want_reset_zero = False

                if swap_eng is not None and swap_eng.resolve() != engine.engine_path.resolve():
                    self.status_changed.emit(f"Switching engine to {swap_eng.name}…")
                    try:
                        engine.close()
                        engine = self._create_engine(swap_eng, roi)
                        roi.reset()
                        post.reset()
                        static_emitted_once = False
                        self.status_changed.emit(self._status_text(engine, roi, cam_reader))
                    except Exception as exc:
                        self.error_occurred.emit(f"Engine swap failed: {exc}")
                        break

                if swap_src is not None:
                    self.status_changed.emit("Switching input source…")
                    if cam_reader is not None:
                        cam_reader.stop()
                        cam_reader = None
                        last_cam_seq = 0
                    if cap is not None:
                        cap.release()
                        cap = None
                    try:
                        cap, cam_reader, static_bgr, is_static = self._open_source(swap_src)
                        self._source = swap_src
                        roi.reset()
                        post.reset()
                        engine.reset_tracker()
                        static_emitted_once = False
                        self.status_changed.emit(self._status_text(engine, roi, cam_reader))
                    except Exception as exc:
                        self.error_occurred.emit(f"Source switch failed: {exc}")
                        time.sleep(0.1)
                        continue

                if want_zero:
                    engine.calibrate_neutral()
                    static_emitted_once = False
                if want_reset_zero:
                    engine.clear_neutral()
                    static_emitted_once = False
                if pp_enabled != prev_pp or mirror_prev != prev_mirror:
                    prev_pp = pp_enabled
                    prev_mirror = mirror_prev
                    static_emitted_once = False

                cap_ms = 0.0
                cam_fps = 0.0
                if is_static:
                    if static_bgr is None:
                        time.sleep(0.05)
                        continue
                    bgr = static_bgr
                    if static_emitted_once:
                        time.sleep(0.08)
                        continue
                elif cam_reader is not None:
                    bgr, new_seq, cap_ms, cam_fps = cam_reader.read_latest(last_cam_seq, timeout=0.1)
                    if bgr is None:
                        continue
                    last_cam_seq = new_seq
                else:
                    if cap is None:
                        time.sleep(0.05)
                        continue
                    t_cap = time.perf_counter()
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        if isinstance(self._source, str):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, bgr = cap.read()
                        if not ok or bgr is None:
                            time.sleep(0.02)
                            continue
                    cap_ms = (time.perf_counter() - t_cap) * 1000.0

                t_roi = time.perf_counter()
                crop_u8, bbox = roi.crop(bgr, static_image=is_static)
                roi_ms = (time.perf_counter() - t_roi) * 1000.0

                pred = engine.infer(crop_u8, static_image=is_static)
                is_glr = isinstance(engine, GlrTrtEngine)
                fit_ms = pred.fit_ms if is_glr else 0.0  # type: ignore[union-attr]

                raw_oxr, map_ms = mapper.map(pred.expression_383)
                final_oxr = post.process(
                    raw_oxr,
                    pred.left_eye_rotvec,
                    pred.right_eye_rotvec,
                    enabled=pp_enabled,
                    smoothing_alpha=0.0 if is_static else smooth_alpha,
                )
                if is_static:
                    static_emitted_once = True

                now = time.perf_counter()
                dt = max(1e-4, now - last_loop_t)
                last_loop_t = now
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0.0 else (ema_fps * 0.85 + inst_fps * 0.15)
                self.frames_processed += 1
                self.avg_fps = ema_fps

                id_253 = None if is_glr else pred.identity_253  # type: ignore[union-attr]
                pkt = TrackingPacket(
                    openxr_weights=final_oxr,
                    expression_383=pred.expression_383,
                    identity_253=id_253,
                    head_rotvec=pred.head_rotvec,
                    left_eye_rotvec=pred.left_eye_rotvec,
                    right_eye_rotvec=pred.right_eye_rotvec,
                    infer_ms=pred.infer_ms,
                    map_ms=map_ms,
                    roi_ms=roi_ms,
                    fit_ms=fit_ms,
                    cap_ms=cap_ms,
                    cam_fps=cam_fps,
                    tracker_fps=ema_fps,
                    vram_used_mb=pred.vram_used_mb,
                    vram_total_mb=pred.vram_total_mb,
                    engine_name=engine.engine_path.name,
                    roi_backend=roi.backend,
                    is_glr=is_glr,
                    static_image=is_static,
                )
                self.frame_ready.emit(pkt)

                if emit_prev and (is_static or (now - last_preview_t) >= 0.033):
                    last_preview_t = now
                    lm2d = pred.landmarks_2d if is_glr else None  # type: ignore[union-attr]
                    tongue_idx = engine.model.tongue if is_glr else None  # type: ignore[union-attr]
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
        except Exception as exc:
            self.error_occurred.emit(f"Tracker error: {exc}")
        finally:
            if cam_reader is not None:
                cam_reader.stop()
            if cap is not None:
                cap.release()
            if engine is not None:
                engine.close()
