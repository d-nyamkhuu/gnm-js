#!/usr/bin/env python3
"""
Measure how far a TensorRT engine is from the original FP32 TFLite model, on held-out frames
(see sample_frames.py), and exit with status 1 if any error is above its limit.

    python evaluate_accuracy.py --model gmr --engine gmr_head_sq_int8_flash.engine

The build scripts run the same check through `build_checked_engine`, so a bad build fails there too.

Reported errors
  gmr  openxr_mae_*       mean |difference| over the 68 avatar weights of a frame (weights are 0-1)
       openxr_channel_max largest error of any single avatar weight in any frame
       expr_rel_l2_*      ||difference|| / ||reference|| of the 383 expression coefficients
       head_deg_max       largest head pose (neck x head) error in degrees
       eye_deg_max        largest eye rotation error in degrees
  glr  px_mean, px_p95, px_max     Euclidean landmark distance in pixels of the 448x448 crop
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from _common import NATIVE_DIR, build_trt_engine, default_cache_root, sha256_file


@dataclass(frozen=True)
class ModelSpec:
    cache_name: str
    input_name: str
    signature: str
    roi_size: int
    padding_mode: str
    outputs: tuple[str, ...]


SPECS = {
    "gmr": ModelSpec(
        "gmr_head",
        "color_image",
        "inference",
        252,
        "replicate",
        ("expression.coefficients", "identity.coefficients", "rotations.rotmats", "translation.camera"),
    ),
    "glr": ModelSpec(
        "glr_head_large",
        "image",
        "serving_default",
        448,
        "constant",
        ("landmarks_pixel", "landmarks_variances"),
    ),
}

# Roughly 1.5 to 2 times what the released build recipe measured on an RTX 3050 (see
# docs/tensorrt-optimization.md). Every reported error needs a limit for every combination.
LIMITS: dict[tuple[str, str], dict[str, float]] = {
    ("gmr", "fp16"): {
        "openxr_mae_mean": 0.001,
        "openxr_mae_worst_frame": 0.003,
        "openxr_channel_max": 0.03,
        "expr_rel_l2_mean": 0.02,
        "expr_rel_l2_max": 0.05,
        "head_deg_max": 0.3,
        "eye_deg_max": 0.3,
    },
    ("gmr", "int8"): {
        "openxr_mae_mean": 0.01,
        "openxr_mae_worst_frame": 0.016,
        "openxr_channel_max": 0.2,
        "expr_rel_l2_mean": 0.25,
        "expr_rel_l2_max": 0.5,
        "head_deg_max": 3.0,
        "eye_deg_max": 5.0,
    },
    ("glr", "fp16"): {"px_mean": 0.6, "px_worst_frame": 0.75, "px_p95": 1.7, "px_max": 10.0},
    ("glr", "int8"): {"px_mean": 0.8, "px_worst_frame": 0.9, "px_p95": 2.0, "px_max": 10.0},
}


class AccuracyError(SystemExit):
    """Ends a script with status 1 and just the message."""


def heldout_reference(model: str, cache_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Held-out inputs with FP32 TFLite outputs. Slow on the CPU, so the result is cached."""
    from sample_frames import collect_eval_frames

    spec = SPECS[model]
    tflite = cache_dir / "model.tflite"
    frames = collect_eval_frames(spec.roi_size, spec.padding_mode)
    model_sha = sha256_file(tflite)
    cache = cache_dir / "heldout_ref.npz"

    if cache.exists():
        with np.load(cache) as z:
            names = [k.removesuffix("__input_u8") for k in z.files if k.endswith("__input_u8")]
            if (
                str(z["model_sha256"]) == model_sha
                and names == list(frames)
                and all(np.array_equal(z[f"{n}__input_u8"], frames[n]) for n in names)
            ):
                return {n: {"input_u8": frames[n], **{k: z[f"{n}__{k}"] for k in spec.outputs}} for n in names}

    from ai_edge_litert.interpreter import Interpreter

    print(f"  Running FP32 TFLite on {len(frames)} held-out frames (CPU, cached afterwards)...")
    t0 = time.perf_counter()
    runner = Interpreter(model_path=str(tflite)).get_signature_runner(spec.signature)
    refs: dict[str, dict[str, np.ndarray]] = {}
    for name, image in frames.items():
        out = runner(**{spec.input_name: image})
        refs[name] = {"input_u8": image, **{k: np.asarray(out[k], dtype=np.float32) for k in spec.outputs}}
    print(f"  Done in {time.perf_counter() - t0:.0f}s")
    flat = {f"{n}__{k}": v for n, d in refs.items() for k, v in d.items()}
    np.savez(cache, model_sha256=np.array(model_sha), **flat)
    return refs


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = (np.einsum("...ij,...ij->...", a, b) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _gmr_metrics(got: list[dict], ref: list[dict]) -> tuple[dict[str, float], list[float]]:
    if str(NATIVE_DIR) not in sys.path:
        sys.path.insert(0, str(NATIVE_DIR))
    from gnm_tracker.app.openxr_mapper import OpenXRExpressionMapper
    from gnm_tracker.app.paths import default_mapper_path

    mapper = OpenXRExpressionMapper(default_mapper_path())
    weights, rel, head, eye = [], [], [], []
    for g, r in zip(got, ref, strict=True):
        ge = g["expression.coefficients"].astype(np.float32).reshape(-1)
        re = r["expression.coefficients"].reshape(-1)
        weights.append(np.abs(mapper.map(ge)[0].copy() - mapper.map(re)[0].copy()))
        rel.append(float(np.linalg.norm(ge - re) / np.linalg.norm(re)))
        # Joint order: neck, head, left eye, right eye. The app uses neck @ head as the head pose.
        gm, rm = (d["rotations.rotmats"].astype(np.float64).reshape(4, 3, 3) for d in (g, r))
        head.append(float(_rotation_error_deg(gm[0] @ gm[1], rm[0] @ rm[1])))
        eye.append(float(_rotation_error_deg(gm[2:], rm[2:]).max()))
    w = np.stack(weights)
    per_frame = w.mean(axis=1)
    return {
        "openxr_mae_mean": float(per_frame.mean()),
        "openxr_mae_worst_frame": float(per_frame.max()),
        "openxr_channel_max": float(w.max()),
        "expr_rel_l2_mean": float(np.mean(rel)),
        "expr_rel_l2_max": float(np.max(rel)),
        "head_deg_max": max(head),
        "eye_deg_max": max(eye),
    }, per_frame.tolist()


def _glr_metrics(got: list[dict], ref: list[dict]) -> tuple[dict[str, float], list[float]]:
    d = np.stack(
        [
            np.linalg.norm(g["landmarks_pixel"].astype(np.float32) - r["landmarks_pixel"], axis=-1).reshape(-1)
            for g, r in zip(got, ref, strict=True)
        ]
    )
    return {
        "px_mean": float(d.mean()),
        "px_worst_frame": float(d.mean(axis=1).max()),
        "px_p95": float(np.percentile(d, 95)),
        "px_max": float(d.max()),
    }, d.mean(axis=1).tolist()


def measure(model: str, engine: Path, cache_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Returns (metrics over all held-out frames, main error per frame)."""
    from trt_runner import TrtRunner

    refs = heldout_reference(model, cache_dir)
    with TrtRunner(engine) as runner:
        got = [runner.infer(r["input_u8"]) for r in refs.values()]
    for name, out in zip(refs, got, strict=True):
        bad = [k for k, v in out.items() if not np.isfinite(v).all()]
        if bad:
            raise AccuracyError(f"{engine.name} returned non-finite {', '.join(bad)} for {name}")
    metrics, per_frame = (_gmr_metrics if model == "gmr" else _glr_metrics)(got, list(refs.values()))
    return metrics, dict(zip(refs, per_frame, strict=True))


def limits_for(model: str, precision: str, overrides: dict[str, float] | None = None) -> dict[str, float]:
    return {**LIMITS[model, precision], **(overrides or {})}


def enforce(label: str, metrics: dict[str, float], limits: dict[str, float]) -> None:
    if set(limits) != set(metrics):
        without = ", ".join(sorted(set(metrics) - set(limits))) or "none"
        unknown = ", ".join(sorted(set(limits) - set(metrics))) or "none"
        raise SystemExit(f"Accuracy limits do not match the metrics (missing: {without}; unknown: {unknown})")
    failed = []
    for name, value in metrics.items():
        ok = value <= limits[name]  # NaN compares false, so it fails
        print(f"    {name:<24s} {value:10.5f}  (limit {limits[name]:g}) {'ok' if ok else 'FAILED'}")
        if not ok:
            failed.append(f"{name}={value:.5g} > {limits[name]:g}")
    if failed:
        raise AccuracyError(f"{label}: accuracy check failed: {'; '.join(failed)}")


def build_checked_engine(
    onnx_path: Path,
    engine_path: Path,
    model: str,
    precision: str,
    cache_dir: Path,
    workspace_mb: int,
    args: argparse.Namespace,
) -> None:
    """
    Compile an engine and compare it with the FP32 TFLite model in `cache_dir` on held-out frames.

    `engine_path` is only written once the engine has passed. One that fails stays next to it as
    `<name>.unverified`, where the app does not look for it, and the script ends with status 1.
    """
    limits = limits_for(model, precision, dict(args.limit))
    unverified = engine_path.with_name(engine_path.name + ".unverified")
    build_trt_engine(onnx_path, unverified, workspace_mb)
    if args.skip_verify:
        print("NOT VERIFIED against TFLite (--skip-verify).")
    else:
        print(f"\n  Held-out accuracy of {engine_path.name} against FP32 TFLite ({precision} limits):")
        metrics, _ = measure(model, unverified, cache_dir)
        enforce(engine_path.name, metrics, limits)
    unverified.replace(engine_path)
    print(f"  Saved {engine_path}")


def parse_limit(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return name, float(value)


def add_check_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--limit",
        type=parse_limit,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override an accuracy limit, e.g. --limit px_mean=1.5 (repeatable)",
    )
    parser.add_argument("--skip-verify", action="store_true", help="Do not measure accuracy (not recommended)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(SPECS), required=True)
    parser.add_argument("--engine", type=Path, action="append", required=True, help="Path, or file name in the cache")
    parser.add_argument("--precision", choices=["fp16", "int8"], help="Which limits apply (default: from the name)")
    parser.add_argument("--cache-dir", type=Path, help="Folder with model.tflite")
    parser.add_argument("--limit", type=parse_limit, action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--json", type=Path, help="Also write the results to this file")
    args = parser.parse_args()

    cache_dir = args.cache_dir or default_cache_root() / SPECS[args.model].cache_name
    results, errors = {}, []
    for engine in args.engine:
        path = engine if engine.exists() else cache_dir / engine
        precision = args.precision or ("int8" if "int8" in path.name else "fp16")
        metrics, per_frame = measure(args.model, path, cache_dir)
        results[path.name] = {"metrics": metrics, "per_frame": per_frame}
        print(f"\n{path.name} ({precision} limits, {len(per_frame)} held-out frames)")
        try:
            enforce(path.name, metrics, limits_for(args.model, precision, dict(args.limit)))
        except AccuracyError as exc:
            errors.append(str(exc))
        print("    per frame: " + ", ".join(f"{k}={v:.4f}" for k, v in per_frame.items()))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
