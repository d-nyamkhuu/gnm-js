"""
`gnm_tracker` — Zero-UI Python SDK for real-time NVIDIA TensorRT 11.5 facial,
gaze, and tongue tracking using Google's full-size GNM v4.0 models
(`gmr_head` and `glr_head_large`).

Mirrors the ergonomics of the npm package `gnm-tracker` without importing PySide6
or ModernGL, so you can integrate TensorRT tracking directly into OpenCV,
PyTorch, Blender, Unreal/Maya Python bridges, or WebSocket/OSC servers.
"""

from __future__ import annotations

from .app.face_roi import FaceDetectorUnavailable, FaceRoiTracker, default_yunet_path
from .app.gnm_head_mesh import GnmHeadMeshDriver, GnmHeadMeshModel, default_gnm_head_npz_path
from .app.openxr_mapper import (
    OPENXR_EXPRESSION_NAMES,
    OpenXRExpressionMapper,
    OpenXRIdx,
    OpenXRSignalPostprocessor,
    apply_eye_look_converter,
)
from .app.paths import default_cache_root, default_mapper_path, resolve_gnm_data_dir
from .app.trt_glr import GlrPrediction, GlrTrtEngine, default_glr_large_cache_dir
from .app.trt_gmr import GmrPrediction, GmrTrtEngine, default_gmr_cache_dir, discover_engines
from .app.trt_runtime import TrtBaseRunner

from .tracker import GnmTrtTracker, TrackingFrame, openxr_weights_to_dict

__all__ = [
    "GnmTrtTracker",
    "TrackingFrame",
    "openxr_weights_to_dict",
    "OPENXR_EXPRESSION_NAMES",
    "OpenXRIdx",
    "OpenXRExpressionMapper",
    "OpenXRSignalPostprocessor",
    "apply_eye_look_converter",
    "GnmHeadMeshModel",
    "GnmHeadMeshDriver",
    "default_gnm_head_npz_path",
    "FaceRoiTracker",
    "FaceDetectorUnavailable",
    "GmrTrtEngine",
    "GmrPrediction",
    "GlrTrtEngine",
    "GlrPrediction",
    "TrtBaseRunner",
    "discover_engines",
    "default_cache_root",
    "default_gmr_cache_dir",
    "default_glr_large_cache_dir",
    "default_mapper_path",
    "default_yunet_path",
    "resolve_gnm_data_dir",
]
