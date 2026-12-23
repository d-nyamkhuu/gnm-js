"""
Fast CPU face ROI tracker compliant with `gmr_head/metadata.json`
(`roi_size=252x252`, `expansion_factor=0.2`, `padding_mode='replicate'`).

Uses OpenCV YuNet (`FaceDetectorYN`) when available, falling back cleanly
to OpenCV's bundled Haar cascade.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .trt_runtime import default_cache_root


def default_yunet_path() -> Path:
    return default_cache_root() / "face_detector" / "face_detection_yunet_2023mar.onnx"


class FaceRoiTracker:
    def __init__(
        self,
        roi_size: int = 252,
        expansion_factor: float = 0.2,
        padding_mode: str = "replicate",
        yunet_path: Path | None = None,
        detect_interval: int = 2,
    ) -> None:
        self.roi_size = roi_size
        self.expansion_factor = expansion_factor
        self.padding_mode = padding_mode
        self.last_crop_rect: tuple[int, int, int, int] = (0, 0, roi_size, roi_size)
        self.detect_interval = max(1, detect_interval)
        self._frame_idx = 0
        self._smooth_cx: float | None = None
        self._smooth_cy: float | None = None
        self._smooth_side: float | None = None
        self._miss_count = 0

        self._yunet = None
        self._yunet_input_size = (0, 0)
        self._haar = None

        yp = yunet_path or default_yunet_path()
        if yp.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(yp),
                    "",
                    (320, 320),
                    score_threshold=0.65,
                    nms_threshold=0.3,
                    top_k=50,
                )
                self._yunet_input_size = (320, 320)
                self.backend = "YuNet"
            except Exception:
                self._yunet = None

        if self._yunet is None:
            haar_xml = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            self._haar = cv2.CascadeClassifier(haar_xml)
            self.backend = "Haar"

    def set_roi_config(self, roi_size: int, padding_mode: str = "replicate") -> None:
        self.roi_size = int(roi_size)
        self.padding_mode = padding_mode

    def reset(self) -> None:
        self._frame_idx = 0
        self._smooth_cx = None
        self._smooth_cy = None
        self._smooth_side = None
        self._miss_count = 0

    def _detect_largest_face(self, bgr: np.ndarray) -> tuple[float, float, float, float] | None:
        h, w = bgr.shape[:2]
        # Downscale large frames for fast CPU detection (<2 ms)
        det_max = 480
        scale = 1.0
        if max(h, w) > det_max:
            scale = det_max / float(max(h, w))
            det_img = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            det_img = bgr

        dh, dw = det_img.shape[:2]
        if self._yunet is not None:
            if (dw, dh) != self._yunet_input_size:
                self._yunet.setInputSize((dw, dh))
                self._yunet_input_size = (dw, dh)
            _, faces = self._yunet.detect(det_img)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: float(f[2] * f[3]))
                x, y, bw, bh = best[:4]
                return float(x / scale), float(y / scale), float(bw / scale), float(bh / scale)
            return None

        if self._haar is not None:
            gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
            if len(faces) > 0:
                x, y, bw, bh = max(faces, key=lambda r: int(r[2] * r[3]))
                return float(x / scale), float(y / scale), float(bw / scale), float(bh / scale)
        return None

    def crop(
        self,
        bgr: np.ndarray,
        static_image: bool = False,
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """
        Returns:
          - rgb_u8_252: shape (1, roi_size, roi_size, 3) uint8 RGB ready for TensorRT
          - bbox_xywh: expanded square crop box in original image coordinates (or None if fallback center crop)
        """
        h, w = bgr.shape[:2]
        should_detect = static_image or self._smooth_cx is None or (self._frame_idx % self.detect_interval == 0)
        self._frame_idx += 1

        det_box: tuple[float, float, float, float] | None = None
        if should_detect:
            det_box = self._detect_largest_face(bgr)

        if det_box is not None:
            x, y, bw, bh = det_box
            cx = x + 0.5 * bw
            cy = y + 0.5 * bh
            side = max(bw, bh) * (1.0 + 2.0 * self.expansion_factor)
            self._miss_count = 0

            if static_image or self._smooth_cx is None or self._smooth_cy is None or self._smooth_side is None:
                self._smooth_cx, self._smooth_cy, self._smooth_side = cx, cy, side
            else:
                # Deadband hysteresis kills micro-jitter while keeping fast tracking
                dist = float(np.hypot(cx - self._smooth_cx, cy - self._smooth_cy))
                size_diff = abs(side - self._smooth_side)
                if dist > self._smooth_side * 0.015:
                    alpha = 0.42 if dist > self._smooth_side * 0.12 else 0.25
                    self._smooth_cx += (cx - self._smooth_cx) * alpha
                    self._smooth_cy += (cy - self._smooth_cy) * alpha
                if size_diff > self._smooth_side * 0.02:
                    s_alpha = 0.35 if size_diff > self._smooth_side * 0.12 else 0.18
                    self._smooth_side += (side - self._smooth_side) * s_alpha
        elif should_detect:
            self._miss_count += 1

        if self._smooth_cx is not None and self._smooth_cy is not None and self._smooth_side is not None and self._miss_count < 30:
            side_i = max(32, int(round(self._smooth_side)))
            x0 = int(round(self._smooth_cx - 0.5 * side_i))
            y0 = int(round(self._smooth_cy - 0.5 * side_i))
            bbox: tuple[int, int, int, int] | None = (x0, y0, side_i, side_i)
        else:
            # Fallback: square center crop
            side_i = min(h, w)
            x0 = (w - side_i) // 2
            y0 = (h - side_i) // 2
            bbox = None

        x1 = x0 + side_i
        y1 = y0 + side_i
        self.last_crop_rect = (x0, y0, side_i, side_i)

        # Pad outside frame edges per model metadata.json (replicate for GMR, constant for GLR)
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(w, x1)
        sy1 = min(h, y1)

        border = cv2.BORDER_CONSTANT if self.padding_mode == "constant" else cv2.BORDER_REPLICATE
        if sx1 <= sx0 or sy1 <= sy0:
            self.last_crop_rect = (0, 0, w, h)
            crop_bgr = cv2.resize(bgr, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)
        else:
            patch = bgr[sy0:sy1, sx0:sx1]
            if pad_l or pad_t or pad_r or pad_b:
                patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, border)
            crop_bgr = cv2.resize(patch, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(crop_rgb[None, ...], dtype=np.uint8), bbox
