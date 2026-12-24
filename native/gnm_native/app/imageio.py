"""Image reading that also works for non-ASCII paths on Windows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image_bgr(path: str | Path) -> np.ndarray:
    """
    Read an image as BGR uint8 with EXIF orientation applied.

    `cv2.imread` passes the path through the ANSI code page on Windows and returns None
    for names such as Cyrillic ones, so the bytes are read by Python and decoded instead.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    data = np.fromfile(p, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise ValueError(f"Not a readable image: {p}")
    return bgr
