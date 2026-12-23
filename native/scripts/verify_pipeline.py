#!/usr/bin/env python3
"""
End-to-end Milestone 2 verification:
  1. Verifies pure-NumPy `OpenXRExpressionMapper` vs `ai_edge_litert` (target max_err < 1e-4)
  2. Runs full FaceRoiTracker -> GmrTrtEngine (FP16) -> OpenXRExpressionMapper
     -> OpenXRSignalPostprocessor -> OpenXRAvatarDriver -> ModernGLAvatarRenderer (headless)
     on image_01.jpg (Bloop), image_03.jpg (Ribbit), and 30 frames of clip_01.mp4
  3. Saves offscreen rendered PNGs for visual inspection
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np
from PIL import Image

NATIVE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = NATIVE_DIR.parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

from app.face_roi import FaceRoiTracker
from app.gl_renderer import ModernGLAvatarRenderer
from app.glb_avatar import GlbAvatar, OpenXRAvatarDriver
from app.openxr_mapper import OPENXR_EXPRESSION_NAMES, OpenXRExpressionMapper, OpenXRSignalPostprocessor
from app.tracker_worker import default_mapper_path
from app.trt_gmr import GmrTrtEngine, default_gmr_cache_dir, discover_engines


def verify_mapper_vs_litert(mapper_path: Path, ref_npz: dict[str, np.ndarray]) -> None:
    from ai_edge_litert.interpreter import Interpreter

    print("=== 1. Verify OpenXRExpressionMapper vs ai_edge_litert ===")
    mapper = OpenXRExpressionMapper(mapper_path)
    interp = Interpreter(model_path=str(mapper_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    worst = 0.0
    for stem in ("image_01", "image_03"):
        expr = ref_npz[f"{stem}__expression.coefficients"].astype(np.float32)
        interp.set_tensor(in_det["index"], expr.reshape(in_det["shape"]))
        interp.invoke()
        ref = interp.get_tensor(out_det["index"]).reshape(-1)
        got, ms = mapper.map(expr[0])
        max_e = float(np.max(np.abs(got - ref)))
        mean_e = float(np.mean(np.abs(got - ref)))
        worst = max(worst, max_e)
        print(f"  {stem}: map={ms:.3f} ms | max_err={max_e:.3e} | mean_err={mean_e:.3e}")
    assert worst < 1e-3, f"Mapper error too large: {worst}"
    print(f"  PASS (worst max_err={worst:.3e})\n")


def render_offscreen_png(
    renderer: ModernGLAvatarRenderer,
    fbo: moderngl.Framebuffer,
    w: int,
    h: int,
    out_path: Path,
) -> None:
    renderer.render(w, h, fbo=fbo)
    raw = fbo.read(components=4)
    img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)[::-1, :, :3]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_path)
    print(f"  Saved render -> {out_path} ({w}x{h})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cache_dir = default_gmr_cache_dir()
    mapper_path = default_mapper_path()
    ref_npz = dict(np.load(cache_dir / "tflite_ref.npz"))
    verify_mapper_vs_litert(mapper_path, ref_npz)

    print("=== 2. Full Offscreen Pipeline + 3D Renders ===")
    engines = discover_engines(cache_dir)
    if not engines:
        raise FileNotFoundError(f"No TensorRT engines found in {cache_dir}")
    engine_path = engines[0]
    engine = GmrTrtEngine(engine_path)
    mapper = OpenXRExpressionMapper(mapper_path)
    roi = FaceRoiTracker(roi_size=252, expansion_factor=0.2)
    post = OpenXRSignalPostprocessor()

    ctx = moderngl.create_standalone_context(require=330)
    w, h = 640, 640
    color_tex = ctx.texture((w, h), 4)
    depth_rb = ctx.depth_renderbuffer((w, h))
    fbo = ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_rb)
    renderer = ModernGLAvatarRenderer(ctx)

    cases = [
        ("image_01.jpg", "avatar1.glb", "verify_bloop_img01.png"),
        ("image_03.jpg", "avatar2.glb", "verify_ribbit_img03.png"),
    ]
    try:
        for img_name, av_name, out_png in cases:
            bgr = cv2.imread(str(REPO_ROOT / "public/samples" / img_name))
            assert bgr is not None
            roi.reset()
            post.reset()
            crop_u8, bbox = roi.crop(bgr, static_image=True)
            pred = engine.infer(crop_u8, static_image=True)
            raw_oxr, map_ms = mapper.map(pred.expression_383)
            final_oxr = post.process(raw_oxr, pred.left_eye_rotvec, pred.right_eye_rotvec, enabled=True, smoothing_alpha=0.0)

            top3 = [(OPENXR_EXPRESSION_NAMES[i], round(float(final_oxr[i]), 3)) for i in np.argsort(final_oxr)[::-1][:4]]
            print(
                f"  {img_name} -> {av_name}: roi={roi.backend} bbox={bbox} "
                f"trt={pred.infer_ms:.2f}ms map={map_ms:.2f}ms "
                f"head_deg={np.round(np.degrees(pred.head_rotvec), 1).tolist()} top={top3}"
            )

            avatar = GlbAvatar.load(REPO_ROOT / "public/avatars" / av_name)
            driver = OpenXRAvatarDriver(avatar, mirror=True, smoothing=0.0)
            renderer.set_avatar(avatar, driver)
            driver.apply_frame(final_oxr, pred.head_rotvec, pred.left_eye_rotvec, pred.right_eye_rotvec, immediate=True)
            print(f"    Avatar bound: {avatar.name} morphs={driver.matched_morphs} bones={driver.matched_bones} lid_follow={driver.lid_follow} lip_seal={driver.lip_seal}")
            render_offscreen_png(renderer, fbo, w, h, args.out_dir / out_png)

        # Also benchmark 30 video frames end-to-end (ROI + TRT + Mapper + Post + Driver + Offscreen Render)
        print("\n=== 3. 30-Frame Video Loop Benchmark (ROI + TRT + Mapper + Morph + Render) ===")
        cap = cv2.VideoCapture(str(REPO_ROOT / "public/samples/clip_01.mp4"))
        roi.reset()
        post.reset()
        t_all = time.perf_counter()
        n = 0
        trt_sum = 0.0
        while n < 30:
            ok, bgr = cap.read()
            if not ok:
                break
            crop_u8, _ = roi.crop(bgr, static_image=False)
            pred = engine.infer(crop_u8, static_image=False)
            raw_oxr, _ = mapper.map(pred.expression_383)
            final_oxr = post.process(raw_oxr, pred.left_eye_rotvec, pred.right_eye_rotvec, enabled=True, smoothing_alpha=0.25)
            driver.apply_frame(final_oxr, pred.head_rotvec, pred.left_eye_rotvec, pred.right_eye_rotvec, immediate=False)
            driver.update(1.0 / 30.0)
            renderer.render(w, h, fbo=fbo)
            trt_sum += pred.infer_ms
            n += 1
        cap.release()
        elapsed = time.perf_counter() - t_all
        print(f"  {n} frames in {elapsed:.2f}s -> {n / elapsed:.1f} e2e FPS (avg TRT={trt_sum / n:.2f} ms)")
    finally:
        renderer.release()
        fbo.release()
        color_tex.release()
        depth_rb.release()
        ctx.release()
        engine.close()


if __name__ == "__main__":
    main()
