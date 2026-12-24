#!/usr/bin/env python3
"""
Headless Python SDK example (`gnm_tracker`) mirroring `examples/headless-custom-input.ts`.

Demonstrates:
  1. Single-image tracking on `public/samples/image_03.jpg` (zero PySide6 / OpenGL imported)
  2. Reading 68 OpenXR blendshapes, 383-dim PCA expressions, 253-dim identity, and 3D head/eye pose
  3. Streaming frames from `public/samples/clip_01.mp4`
  4. Hot-swapping live from `gmr` -> `glr` (729 dense landmarks)
  5. Optional headless 3D vertex/normal evaluation of Google's `gnm_head.npz` (383-PCA)
"""

from __future__ import annotations

import sys
from pathlib import Path

from gnm_tracker import (
    GnmHeadMeshDriver,
    GnmHeadMeshModel,
    GnmTrtTracker,
    OpenXRIdx,
    default_gnm_head_npz_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    # Verify zero GUI dependencies were pulled in
    assert "PySide6" not in sys.modules and "moderngl" not in sys.modules

    sample_img = REPO_ROOT / "public" / "samples" / "image_03.jpg"
    sample_vid = REPO_ROOT / "public" / "samples" / "clip_01.mp4"

    with GnmTrtTracker(mode="gmr") as tracker:
        # 1. Static photo inference (accepts file path, PIL.Image, or OpenCV ndarray)
        frame = tracker.predict(sample_img, static_image=True)
        oxr = frame.openxr_dict()
        print(
            f"[Photo · {frame.mode.upper()} · {frame.engine_name}] "
            f"JawDrop={frame.openxr_weights[OpenXRIdx.JAW_DROP]:.2f} "
            f"EyesClosedL={oxr['EyesClosedL']:.2f} "
            f"head_rad={frame.head_rotvec.round(3).tolist()} "
            f"infer={frame.infer_ms:.1f} ms | total={frame.total_ms:.1f} ms"
        )

        # 2. Optional headless 3D mesh evaluation (17,821 vertices, zero OpenGL)
        npz_path = default_gnm_head_npz_path()
        if npz_path.exists():
            model = GnmHeadMeshModel(npz_path)
            drv = GnmHeadMeshDriver(model, mirror=False, use_identity=True)
            drv.apply_frame(
                frame.expression_383,
                frame.identity_253,
                frame.head_rotvec,
                frame.left_eye_rotvec,
                frame.right_eye_rotvec,
                immediate=True,
            )
            print(f"[GNM Head 383-PCA] vertices={drv.cur_positions.shape}, normals={drv.cur_normals.shape}")

        # 3. Video stream (or pass source=0 for live webcam)
        latencies = [f.infer_ms for f in tracker.stream(sample_vid, max_frames=30)]
        print(f"[Video Stream · GMR] {len(latencies)} frames | mean TRT={sum(latencies)/len(latencies):.2f} ms")

        # 4. Hot-swap to glr_head_large (729 dense landmarks + tongue)
        tracker.set_mode("glr")
        glr_frame = tracker.predict(sample_img, static_image=True)
        lm_shape = glr_frame.landmarks_2d.shape if glr_frame.landmarks_2d is not None else None
        print(
            f"[Hot-swap · {glr_frame.mode.upper()} · {glr_frame.engine_name}] "
            f"landmarks={lm_shape} | JawDrop={glr_frame.openxr_weights[OpenXRIdx.JAW_DROP]:.2f} "
            f"| infer={glr_frame.infer_ms:.1f} ms | fit={glr_frame.fit_ms:.1f} ms"
        )


if __name__ == "__main__":
    main()
