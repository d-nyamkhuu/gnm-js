#!/usr/bin/env python3
"""
Benchmark TensorRT 11.5 engines of `gmr_head` (default) or `glr_head_large` on the GPU, using native
`execute_async_v3` + CUDA streams.

Measures, per engine:
  - Engine file size & deserialize/load time
  - GPU memory: `engine` is what loading this engine added, `device` is everything in use on the
    GPU at that moment, including the driver, the desktop and other programs
  - Warm latency incl. upload and download (mean, median, p95 over 100 runs after 20 warmup)
  - 20-second continuous run (first 5s vs last 5s to detect throttling)

Accuracy is measured separately, on held-out frames, by `evaluate_accuracy.py`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gnm_tracker.tools._common import default_cache_root
from gnm_tracker.tools.evaluate_accuracy import SPECS, heldout_reference
from gnm_tracker.tools.trt_runner import TrtRunner


def benchmark_engine(engine_path: Path, sample: np.ndarray, warmup: int, iters: int, soak_sec: float) -> dict:
    print(f"\n================ {engine_path.name} ================")
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    with TrtRunner(engine_path) as runner:
        print(
            f"Size: {size_mb:.2f} MB | Load: {runner.load_ms:.1f} ms | VRAM engine: {runner.mem_engine_mb:.0f} MB, "
            f"whole device: {runner.mem_used_mb:.0f} of {runner.mem_total_mb:.0f} MB"
        )

        def timed_run() -> float:
            t0 = time.perf_counter()
            runner.infer(sample)
            return (time.perf_counter() - t0) * 1000.0

        for _ in range(warmup):
            timed_run()
        lat = np.array([timed_run() for _ in range(iters)])
        mean_ms, median_ms, p95_ms = float(lat.mean()), float(np.median(lat)), float(np.percentile(lat, 95))
        print(
            f"  Warm latency ({iters} runs, H2D+compute+D2H): mean={mean_ms:.2f} ms | median={median_ms:.2f} ms | "
            f"p95={p95_ms:.2f} ms | {1000.0 / mean_ms:.1f} FPS"
        )
        result = {
            "engine_file": engine_path.name,
            "engine_size_mb": round(size_mb, 2),
            "load_ms": round(runner.load_ms, 1),
            "vram_engine_mb": round(runner.mem_engine_mb, 1),
            "vram_whole_device_mb": round(runner.mem_used_mb, 1),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(median_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": round(1000.0 / mean_ms, 1),
        }
        if soak_sec <= 0:
            return result

        print(f"  Running continuously for {soak_sec:.0f}s...")
        runs: list[tuple[float, float]] = []  # (elapsed s, latency ms)
        t_start = time.perf_counter()
        while not runs or runs[-1][0] < soak_sec:
            ms = timed_run()
            runs.append((time.perf_counter() - t_start, ms))
        elapsed = runs[-1][0]
        first5 = 1000.0 / float(np.mean([ms for t, ms in runs if t <= 5.0]))
        last5 = 1000.0 / float(np.mean([ms for t, ms in runs if t >= elapsed - 5.0]))
        print(
            f"  Sustained ({len(runs)} frames in {elapsed:.1f}s): avg={len(runs) / elapsed:.1f} FPS | "
            f"first 5s={first5:.1f} FPS | last 5s={last5:.1f} FPS"
        )
        return result | {
            "sustained_fps": round(len(runs) / elapsed, 1),
            "sustained_first5_fps": round(first5, 1),
            "sustained_last5_fps": round(last5, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT engines")
    parser.add_argument("--model", choices=sorted(SPECS), default="gmr")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--engines", nargs="+", default=["fp16", "fp16_flash", "sq_int8_flash"], help="Engine tags")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--soak-sec", type=float, default=20.0, help="0 skips the continuous run")
    args = parser.parse_args()

    spec = SPECS[args.model]
    cache_dir: Path = args.cache_dir or default_cache_root() / spec.cache_name
    paths = [cache_dir / f"{spec.cache_name}_{tag}.engine" for tag in args.engines]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Not found in {cache_dir}: {', '.join(missing)}")

    sample = next(iter(heldout_reference(args.model, cache_dir).values()))["input_u8"]
    results = [benchmark_engine(p, sample, args.warmup, args.iters, args.soak_sec) for p in paths]
    out_json = cache_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_json}")


if __name__ == "__main__":
    main()
