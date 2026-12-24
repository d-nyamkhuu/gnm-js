"""Starts the desktop app (`gnm-tracker app`). PySide6 is only imported when the app is started."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .gnm_head_mesh import default_gnm_head_npz_path
from .gnm_head_santa import SANTAS
from .paths import asset_path, default_cache_root
from .trt_gmr import discover_engines

SAMPLES = {"video": "clip_01.mp4", "image1": "image_01.jpg", "image3": "image_03.jpg"}


def resolve_source(raw: str) -> str | int:
    low = raw.lower()
    if low in ("webcam", "cam"):
        return 0
    if low.isdigit():
        return int(low)
    if low in SAMPLES:
        return str(asset_path(f"samples/{SAMPLES[low]}"))
    return raw


def resolve_avatar(raw: str) -> Path:
    if raw.lower() in ("gnm", "gnm_head", "head"):
        return default_gnm_head_npz_path()
    if Path(raw.lower()) in SANTAS:
        return Path(raw.lower())
    if raw in ("1", "2", "3", "4"):
        return asset_path(f"avatars/avatar{raw}.glb")
    return Path(raw)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", default="webcam", help="webcam | <camera number> | video | image1 | image3 | <path>")
    parser.add_argument("--avatar", default="1", help="1..4 | santa | santa-cartoon | gnm | <path to .glb/.npz>")
    parser.add_argument("--engine", type=Path, help="Path to TensorRT .engine (default: auto-discovered best engine)")
    parser.add_argument("--smoke-test-sec", type=float, default=0.0, help="Auto-exit after N seconds printing stats")


def run(args: argparse.Namespace) -> int:
    engine = args.engine or next(iter(discover_engines()), None)
    if engine is None:
        print(f"No TensorRT .engine found under {default_cache_root()}. Run `gnm-tracker setup` first.", file=sys.stderr)
        return 2

    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    # Configure OpenGL 3.3 Core Profile with 4x MSAA BEFORE creating QApplication
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv[:1])
    win = MainWindow(
        initial_source=resolve_source(args.source),
        initial_avatar=resolve_avatar(args.avatar),
        initial_engine=engine,
        smoke_test_sec=args.smoke_test_sec,
    )
    win.show()
    code = app.exec()
    # Never tear down Python while the CUDA thread is still running.
    win.worker.request_stop()
    win.worker.wait()
    return code
