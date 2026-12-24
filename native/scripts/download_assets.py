#!/usr/bin/env python3
"""
Download the supporting assets of the native app at pinned commits, verifying every SHA-256,
into %LOCALAPPDATA%/gnm-native-cache (outside OneDrive):
  1. Google `gnm-expression-mapper-v4` (383 PCA -> 68 OpenXR MLP, 2.6 MB)
  2. OpenCV YuNet face detector ONNX (227 KB)
  3. With --gnm-head: Google's 383-PCA GNM head mesh (51 MB) for the "GNM Head" avatar
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import default_cache_root, download_pinned
from model_pins import GNM_HEAD, OPENXR_MAPPER, YUNET, PinnedFile


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cache-dir", type=Path, default=default_cache_root(), help="Cache root")
    parser.add_argument("--gnm-head", action="store_true", help="Also download gnm_head.npz (51 MB)")
    args = parser.parse_args()

    root: Path = args.cache_dir
    wanted: list[tuple[PinnedFile, Path]] = [
        (OPENXR_MAPPER, root / "openxr_mapper" / "model.tflite"),
        (YUNET, root / "face_detector" / "face_detection_yunet_2023mar.onnx"),
    ]
    if args.gnm_head:
        wanted.append((GNM_HEAD, root / "gnm_head_model" / "v4_0" / "gnm_head.npz"))
    for pin, dest in wanted:
        download_pinned(pin.repo_id, pin.path, dest, pin.revision, pin.sha256)
    print(f"\nDone! Supporting assets ready under: {root}")


if __name__ == "__main__":
    main()
