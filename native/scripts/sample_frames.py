"""
Calibration and held-out evaluation frames, cut from the bundled samples.

INT8 calibration only ever sees CALIB_CLIP_FRAMES of clip_01.mp4 (plus any extra media the
caller adds). Accuracy is measured on EVAL_CLIP_FRAMES and on the two still photos, none of which
is calibrated on. The gap between the two ranges keeps near-identical neighbours apart.

Limits of this split: the clip and image_01 show the same person in the same room, so only
image_03 is an unseen person. It is far too little data to describe accuracy across people,
lighting or cameras. Calibrate with `--calib-media` on more varied footage if you have it.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from _common import NATIVE_DIR, SAMPLES_DIR, VERIFY_IMAGES

CLIP = SAMPLES_DIR / "clip_01.mp4"
CALIB_CLIP_FRAMES = range(0, 60)
EVAL_CLIP_FRAMES = range(65, 100, 3)
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def read_image_bgr(path: Path) -> np.ndarray:
    # imdecode, because cv2.imread cannot open non-ASCII paths on Windows
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot decode image: {path}")
    return img


def read_video_bgr(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield bgr
    finally:
        cap.release()


def _crop_square(bgr: np.ndarray, roi_size: int, scale: float, y_frac: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    side = int(min(h, w) * scale)
    x0, y0 = (w - side) // 2, int((h - side) * y_frac)
    patch = bgr[y0 : y0 + side, x0 : x0 + side]
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)


def collect_calib_frames(roi_size: int, max_frames: int = 96, extra_media: Sequence[Path] = ()) -> list[np.ndarray]:
    """(1, roi, roi, 3) uint8 RGB crops with varied framing, mirroring and brightness."""
    reserved = {p.resolve() for p in VERIFY_IMAGES}
    sources: list[np.ndarray] = [f for i, f in enumerate(read_video_bgr(CLIP)) if i in CALIB_CLIP_FRAMES]
    if len(sources) != len(CALIB_CLIP_FRAMES):
        raise RuntimeError(f"{CLIP} has too few frames for calibration ({len(sources)})")
    for path in extra_media:
        if path.resolve() in reserved or path.resolve() == CLIP.resolve():
            raise ValueError(f"{path} is held out for the accuracy check and cannot be used for calibration")
        if path.suffix.lower() in VIDEO_SUFFIXES:
            sources.extend(read_video_bgr(path))
        else:
            sources.append(read_image_bgr(path))

    crops: list[np.ndarray] = []
    for i, bgr in enumerate(sources):
        crop = _crop_square(bgr, roi_size, scale=(1.0, 0.9, 0.8)[i % 3], y_frac=(0.25, 0.5, 0.7)[(i // 3) % 3])
        crops += [crop, cv2.flip(crop, 1)]
    if len(crops) > max_frames:
        crops = [crops[i] for i in np.linspace(0, len(crops) - 1, max_frames, dtype=int)]

    rng = np.random.default_rng(123)
    out: list[np.ndarray] = []
    for i, c in enumerate(crops):
        if i % 4 == 3:
            jittered = c.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
            c = np.clip(jittered, 0, 255).astype(np.uint8)
        out.append(np.ascontiguousarray(c[None, ...]))
    return out


def collect_eval_frames(roi_size: int, padding_mode: str) -> dict[str, np.ndarray]:
    """Held-out crops, located by the same face tracker that the app uses."""
    if str(NATIVE_DIR) not in sys.path:
        sys.path.insert(0, str(NATIVE_DIR))
    from gnm_tracker.app.face_roi import FaceRoiTracker

    roi = FaceRoiTracker(roi_size=roi_size, expansion_factor=0.2)
    roi.set_roi_config(roi_size, padding_mode)
    frames: dict[str, np.ndarray] = {}
    for i, bgr in enumerate(read_video_bgr(CLIP)):
        crop, _ = roi.crop(bgr, static_image=False)
        if i in EVAL_CLIP_FRAMES:
            if crop is None:
                raise RuntimeError(f"No face found in held-out frame {i} of {CLIP.name}")
            frames[f"clip_{i:03d}"] = np.array(crop)
    for path in VERIFY_IMAGES:
        crop, _ = roi.crop(read_image_bgr(path), static_image=True)
        if crop is None:
            raise RuntimeError(f"No face found in {path.name}")
        frames[path.stem] = np.array(crop)
    return frames
