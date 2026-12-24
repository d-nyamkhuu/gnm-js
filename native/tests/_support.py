"""Shared test helpers. Replaces TensorRT/CUDA with empty stand-ins, so no GPU is touched."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

NATIVE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = NATIVE_DIR.parent
SAMPLE_PHOTO = REPO_ROOT / "public/samples/image_03.jpg"
sys.path.insert(0, str(NATIVE_DIR))

sys.modules["tensorrt"] = types.ModuleType("tensorrt")
_cuda = types.ModuleType("cuda")
_bindings = types.ModuleType("cuda.bindings")
_bindings.runtime = types.ModuleType("cuda.bindings.runtime")
_cuda.bindings = _bindings
sys.modules.update({"cuda": _cuda, "cuda.bindings": _bindings, "cuda.bindings.runtime": _bindings.runtime})

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class FakeRunner:
    """Stands in for `TrtBaseRunner`: returns canned network outputs."""

    fail_names: set[str] = set()
    created: list[str] = []

    def __init__(self, engine_path) -> None:
        self.engine_path = Path(engine_path)
        type(self).created.append(self.engine_path.name)
        if self.engine_path.name in FakeRunner.fail_names:
            raise RuntimeError("out of memory")
        self.closed = False
        self._outputs: dict = {}

    def execute(self, _name, _arr) -> float:
        if self.closed:
            raise RuntimeError("closed")
        return 1.0

    @staticmethod
    def vram_mb() -> tuple[float, float]:
        return 1.0, 2.0

    def close(self) -> None:
        self.closed = True


def fake_mapper():
    class Mapper:
        def __init__(self, *_a) -> None:
            pass

        def map(self, expr):
            out = np.zeros(68, dtype=np.float32)
            out[24] = 0.6  # JawDrop
            return out, 0.0

    return Mapper


class FakeRoi:
    """Finds a "face" in every frame whose first pixel is not black."""

    backend = "fake"
    last_crop_rect = (0, 0, 64, 64)

    def __init__(self, *_a, **_k) -> None:
        self.roi_size = 252

    def set_roi_config(self, size, _padding="replicate") -> None:
        self.roi_size = size

    def reset(self) -> None:
        pass

    def crop(self, bgr, static_image=False):
        if not bgr[0, 0].any():
            return None, None
        return np.zeros((1, self.roi_size, self.roi_size, 3), dtype=np.uint8), (0, 0, 64, 64)


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], dtype=np.float32)


def gmr_outputs(head_yaw_deg: float = 0.0, gaze_yaw_deg: float = 0.0) -> dict:
    rots = np.stack([np.eye(3), rot_y(head_yaw_deg), rot_y(gaze_yaw_deg), rot_y(gaze_yaw_deg)]).astype(np.float32)
    rots[0] = np.diag([1.0, -1.0, -1.0])
    return {
        "expression.coefficients": (0, np.zeros((1, 383), np.float32)),
        "identity.coefficients": (0, np.zeros((1, 253), np.float32)),
        "rotations.rotmats": (0, rots[None]),
        "translation.camera": (0, np.zeros((1, 3), np.float32)),
    }
