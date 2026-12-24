"""
Fast CPU face ROI tracker compliant with `gmr_head/metadata.json`
(`roi_size=252x252`, `expansion_factor=0.2`, `padding_mode='replicate'`).

Uses OpenCV YuNet (`FaceDetectorYN`). OpenCV 4's bundled Haar cascade is used when the
YuNet model is missing; OpenCV 5 no longer ships it, so there YuNet is required.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .paths import default_cache_root

# Consecutive missed detections during which the last box is kept (motion blur, a hand
# passing by). After that the face counts as lost and the box is discarded.
MAX_MISSES = 3


class FaceDetectorUnavailable(RuntimeError):
    """No usable face detector: the YuNet model is missing and OpenCV has no Haar cascade."""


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
        self._smooth: tuple[float, float, float] | None = None  # cx, cy, side
        self._miss_count = 0

        self._yunet = None
        self._yunet_input_size = (0, 0)
        self._haar = None
        self.backend = ""

        problems: list[str] = []
        yp = Path(yunet_path) if yunet_path is not None else default_yunet_path()
        self._init_yunet(yp, problems)
        if self._yunet is None:
            self._init_haar(problems)
        if self._yunet is None and self._haar is None:
            raise FaceDetectorUnavailable(
                f"No face detector available (OpenCV {cv2.__version__}): {'; '.join(problems)}. "
                "Run native/scripts/download_assets.py to fetch the YuNet model."
            )

    def _init_yunet(self, path: Path, problems: list[str]) -> None:
        if not hasattr(cv2, "FaceDetectorYN"):
            problems.append("this OpenCV build has no FaceDetectorYN")
            return
        if not path.is_file():
            problems.append(f"YuNet model not found at {path}")
            return
        try:
            # Load from memory: OpenCV cannot open non-ASCII paths on Windows.
            self._yunet = cv2.FaceDetectorYN.create(
                "onnx",
                np.fromfile(path, dtype=np.uint8),
                np.empty(0, dtype=np.uint8),
                (320, 320),
                score_threshold=0.65,
                nms_threshold=0.3,
                top_k=50,
            )
            self._yunet_input_size = (320, 320)
            self.backend = "YuNet"
        except Exception as exc:
            self._yunet = None
            problems.append(f"YuNet failed to load ({exc})")

    def _init_haar(self, problems: list[str]) -> None:
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            problems.append("this OpenCV build has no Haar cascade")
            return
        cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        if cascade.empty():
            problems.append("the Haar cascade file could not be loaded")
            return
        self._haar = cascade
        self.backend = "Haar"

    def set_roi_config(self, roi_size: int, padding_mode: str = "replicate") -> None:
        self.roi_size = int(roi_size)
        self.padding_mode = padding_mode

    def reset(self) -> None:
        self._frame_idx = 0
        self._smooth = None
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

    def _detect_roi(self, bgr: np.ndarray) -> tuple[float, float, float] | None:
        box = self._detect_largest_face(bgr)
        if box is None:
            return None
        x, y, bw, bh = box
        return x + 0.5 * bw, y + 0.5 * bh, max(bw, bh) * (1.0 + 2.0 * self.expansion_factor)

    @staticmethod
    def _smoothed(
        prev: tuple[float, float, float], new: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        pcx, pcy, pside = prev
        cx, cy, side = new
        dist = float(np.hypot(cx - pcx, cy - pcy))
        size_diff = abs(side - pside)
        # A different face, or one that moved out of the old box: do not glide over to it.
        if dist > pside * 0.5 or size_diff > pside * 0.5:
            return new
        # Deadband hysteresis kills micro-jitter while keeping fast tracking
        if dist > pside * 0.015:
            alpha = 0.42 if dist > pside * 0.12 else 0.25
            pcx += (cx - pcx) * alpha
            pcy += (cy - pcy) * alpha
        if size_diff > pside * 0.02:
            pside += (side - pside) * (0.35 if size_diff > pside * 0.12 else 0.18)
        return pcx, pcy, pside

    def locate(self, bgr: np.ndarray, static_image: bool = False) -> tuple[float, float, float] | None:
        """Return the face ROI as (cx, cy, side) in image pixels, or None when there is no face."""
        if static_image:
            # Stills are independent: neither read nor write the temporal state.
            return self._detect_roi(bgr)

        # Every frame while searching or after a miss, so a lost face is picked up at once.
        should_detect = self._smooth is None or self._miss_count > 0 or self._frame_idx % self.detect_interval == 0
        self._frame_idx += 1
        if should_detect:
            found = self._detect_roi(bgr)
            if found is not None:
                self._miss_count = 0
                self._smooth = found if self._smooth is None else self._smoothed(self._smooth, found)
            elif self._smooth is not None:
                self._miss_count += 1
                if self._miss_count > MAX_MISSES:
                    self._smooth = None
                    self._miss_count = 0
        return self._smooth

    def crop(
        self,
        bgr: np.ndarray,
        static_image: bool = False,
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        """
        Returns:
          - crop: (1, roi_size, roi_size, 3) uint8 RGB ready for TensorRT, or None without a face
          - bbox_xywh: expanded square crop box in original image coordinates, or None without a face
        """
        roi = self.locate(bgr, static_image)
        if roi is None:
            return None, None

        h, w = bgr.shape[:2]
        cx, cy, side = roi
        side_i = max(32, int(round(side)))
        x0 = int(round(cx - 0.5 * side_i))
        y0 = int(round(cy - 0.5 * side_i))
        x1, y1 = x0 + side_i, y0 + side_i
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if sx1 <= sx0 or sy1 <= sy0:  # box entirely outside this frame
            self.reset()
            return None, None

        # Pad outside frame edges per model metadata.json (replicate for GMR, constant for GLR)
        patch = bgr[sy0:sy1, sx0:sx1]
        pad_t, pad_b, pad_l, pad_r = sy0 - y0, y1 - sy1, sx0 - x0, x1 - sx1
        if pad_l or pad_t or pad_r or pad_b:
            border = cv2.BORDER_CONSTANT if self.padding_mode == "constant" else cv2.BORDER_REPLICATE
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, border)
        crop_bgr = cv2.resize(patch, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)

        bbox = (x0, y0, side_i, side_i)
        self.last_crop_rect = bbox
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(crop_rgb[None, ...], dtype=np.uint8), bbox
