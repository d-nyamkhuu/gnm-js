#!/usr/bin/env python3
"""
Entry point for GNM-Native Avatar Studio (PySide6 + ModernGL + TensorRT 11.5 gmr_head).

Examples:
  native\\.venv\\Scripts\\python.exe native\\run_app.py
  native\\.venv\\Scripts\\python.exe native\\run_app.py --source video --avatar 2
  native\\.venv\\Scripts\\python.exe native\\run_app.py --source video --smoke-test-sec 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
REPO_ROOT = NATIVE_DIR.parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from gnm_tracker.app.gnm_head_mesh import default_gnm_head_npz_path
from gnm_tracker.app.main_window import MainWindow
from gnm_tracker.app.paths import default_cache_root
from gnm_tracker.app.trt_gmr import discover_engines


def resolve_source(raw: str) -> str | int:
    low = raw.lower()
    if low in ("webcam", "cam", "0"):
        return 0
    if low.isdigit():
        return int(low)
    if low == "video":
        return str(REPO_ROOT / "public/samples/clip_01.mp4")
    if low == "image1":
        return str(REPO_ROOT / "public/samples/image_01.jpg")
    if low == "image3":
        return str(REPO_ROOT / "public/samples/image_03.jpg")
    return raw


def resolve_avatar(raw: str) -> Path:
    low = raw.lower()
    if low in ("gnm", "gnm_head", "head"):
        return default_gnm_head_npz_path()
    if raw in ("1", "2", "3", "4"):
        return REPO_ROOT / f"public/avatars/avatar{raw}.glb"
    return Path(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="GNM-Native Avatar Studio")
    parser.add_argument("--source", default="webcam", help="webcam | video | image1 | image3 | <path>")
    parser.add_argument("--avatar", default="1", help="1..4 | gnm | <path to .glb/.npz>")
    parser.add_argument("--engine", default=None, help="Path to TensorRT .engine (default: auto-discovered best engine)")
    parser.add_argument("--smoke-test-sec", type=float, default=0.0, help="Auto-exit after N seconds printing stats")
    args = parser.parse_args()

    # Configure OpenGL 3.3 Core Profile with 4x MSAA BEFORE creating QApplication
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    engines = discover_engines()
    if args.engine:
        engine_path = Path(args.engine)
    elif engines:
        engine_path = engines[0]
    else:
        print(
            f"No TensorRT .engine found under {default_cache_root()}. "
            "Build one first, see native/README.md.",
            file=sys.stderr,
        )
        return 2

    source = resolve_source(args.source)
    avatar_path = resolve_avatar(args.avatar)

    app = QApplication(sys.argv)
    win = MainWindow(
        repo_root=REPO_ROOT,
        initial_source=source,
        initial_avatar=avatar_path,
        initial_engine=engine_path,
        smoke_test_sec=args.smoke_test_sec,
    )
    win.show()
    code = app.exec()
    # Never tear down Python while the CUDA thread is still running.
    win.worker.request_stop()
    win.worker.wait()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
