#!/usr/bin/env python3
"""
Benchmark TensorRT 11.5 `gmr_head` engines (e.g. `fp16`, `fp16_flash`, `sq_int8_flash`)
on GPU using native `execute_async_v3` + CUDA streams.

Measures:
  - Engine file size & deserialize/load time
  - GPU memory usage (CUDA MemGetInfo delta & device used MiB)
  - Warm latency (mean, median, p95 ms/frame, FPS over 100 runs after 20 warmup)
  - 20-second continuous soak test FPS (first 5s vs last 5s to detect throttling)
  - Per-output numerical accuracy vs. TFLite FP32 reference (`tflite_ref.npz`)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart

from _common import check_cuda, default_cache_root


def default_cache_dir() -> Path:
    return default_cache_root() / "gmr_head"


def trt_dtype_to_np(dtype: trt.DataType) -> np.dtype:
    return np.dtype(trt.nptype(dtype))


class TrtRunner:
    def __init__(self, engine_path: Path):
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)

        res = cudart.cudaMemGetInfo()
        check_cuda(res, "cudaMemGetInfo before load")
        _, free_before, total = res
        self.mem_total_mb = total / (1024 * 1024)
        self.mem_used_before_mb = (total - free_before) / (1024 * 1024)

        t0 = time.perf_counter()
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.load_ms = (time.perf_counter() - t0) * 1000.0

        err, self.stream = cudart.cudaStreamCreate()
        check_cuda(err, "cudaStreamCreate")

        # Allocate device & pinned host buffers for every I/O tensor
        self.inputs: dict[str, tuple[int, np.ndarray, tuple[int, ...], np.dtype]] = {}
        self.outputs: dict[str, tuple[int, np.ndarray, tuple[int, ...], np.dtype]] = {}
        self.device_ptrs: list[int] = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
            dtype = trt_dtype_to_np(self.engine.get_tensor_dtype(name))
            mode = self.engine.get_tensor_mode(name)
            host_buf = np.empty(shape, dtype=dtype)
            nbytes = host_buf.nbytes

            err, dev_ptr = cudart.cudaMalloc(nbytes)
            check_cuda(err, f"cudaMalloc({name}, {nbytes})")
            self.device_ptrs.append(dev_ptr)
            self.context.set_tensor_address(name, dev_ptr)

            if mode == trt.TensorIOMode.INPUT:
                self.inputs[name] = (dev_ptr, host_buf, shape, dtype)
            else:
                self.outputs[name] = (dev_ptr, host_buf, shape, dtype)

        _, free_after, _ = cudart.cudaMemGetInfo()
        self.mem_used_after_mb = (total - free_after) / (1024 * 1024)
        self.mem_delta_mb = self.mem_used_after_mb - self.mem_used_before_mb

    def infer(self, color_image_u8: np.ndarray, copy_outputs: bool = True) -> dict[str, np.ndarray]:
        dev_in, host_in, shape, dtype = self.inputs["color_image"]
        if color_image_u8.dtype != dtype or tuple(color_image_u8.shape) != shape:
            host_in[...] = color_image_u8.astype(dtype).reshape(shape)
        else:
            np.copyto(host_in, color_image_u8)

        check_cuda(
            cudart.cudaMemcpyAsync(
                dev_in,
                host_in.ctypes.data,
                host_in.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream,
            ),
            "H2D",
        )
        ok = self.context.execute_async_v3(self.stream)
        if not ok:
            raise RuntimeError("execute_async_v3 returned False")

        if copy_outputs:
            for name, (dev_out, host_out, _, _) in self.outputs.items():
                check_cuda(
                    cudart.cudaMemcpyAsync(
                        host_out.ctypes.data,
                        dev_out,
                        host_out.nbytes,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                        self.stream,
                    ),
                    f"D2H({name})",
                )
        check_cuda(cudart.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")
        return {name: host_out.copy() for name, (_, host_out, _, _) in self.outputs.items()} if copy_outputs else {}

    def close(self) -> None:
        for ptr in self.device_ptrs:
            cudart.cudaFree(ptr)
        self.device_ptrs.clear()
        if hasattr(self, "stream") and self.stream:
            cudart.cudaStreamDestroy(self.stream)
            self.stream = None
        del self.context
        del self.engine
        del self.runtime


def benchmark_engine(
    label: str,
    engine_path: Path,
    ref_npz: dict[str, np.ndarray],
    warmup: int = 20,
    iters: int = 100,
    soak_sec: float = 20.0,
) -> dict:
    print(f"\n================ {label} ({engine_path.name}) ================")
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    runner = TrtRunner(engine_path)
    try:
        # 1. Accuracy vs TFLite FP32 reference
        out_keys = [
            "expression.coefficients",
            "identity.coefficients",
            "rotations.rotmats",
            "translation.camera",
        ]
        stems = sorted({k.split("__")[0] for k in ref_npz.keys() if k.endswith("__input_u8")})
        acc: dict[str, dict[str, dict[str, float]]] = {}
        print(f"Size: {size_mb:.2f} MB | Load: {runner.load_ms:.1f} ms | VRAM delta: {runner.mem_delta_mb:.1f} MB (used: {runner.mem_used_after_mb:.1f}/{runner.mem_total_mb:.0f} MB)")
        for stem in stems:
            inp = ref_npz[f"{stem}__input_u8"]
            got = runner.infer(inp, copy_outputs=True)
            acc[stem] = {}
            print(f"  Accuracy vs TFLite FP32 ({stem}):")
            for k in out_keys:
                r = ref_npz[f"{stem}__{k}"].astype(np.float32)
                g = got[k].astype(np.float32)
                diff = np.abs(g - r)
                mae = float(np.mean(diff))
                max_e = float(np.max(diff))
                rel_l2 = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))
                cos = float(
                    np.dot(g.reshape(-1), r.reshape(-1))
                    / ((np.linalg.norm(g) * np.linalg.norm(r)) + 1e-12)
                )
                acc[stem][k] = {"mae": mae, "max_err": max_e, "rel_l2": rel_l2, "cosine": cos}
                print(
                    f"    {k:<24s} mae={mae:.3e}  max={max_e:.3e}  "
                    f"rel_l2={rel_l2 * 100:.3f}%  cos={cos:.6f}"
                )

        # 2. Warmup + timed latency (GPU + H2D/D2H e2e)
        sample_inp = ref_npz[f"{stems[0]}__input_u8"]
        for _ in range(warmup):
            runner.infer(sample_inp, copy_outputs=True)

        latencies_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            runner.infer(sample_inp, copy_outputs=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat = np.array(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(lat))
        med_ms = float(np.median(lat))
        p95_ms = float(np.percentile(lat, 95))
        fps = 1000.0 / mean_ms
        print(
            f"  Warm latency ({iters} runs, H2D+compute+D2H): "
            f"mean={mean_ms:.2f} ms | median={med_ms:.2f} ms | p95={p95_ms:.2f} ms | {fps:.1f} FPS"
        )

        # 3. 20s continuous soak test
        print(f"  Running {soak_sec:.0f}s continuous soak test...")
        t_start = time.perf_counter()
        buckets: list[tuple[float, float]] = []
        total_frames = 0
        while True:
            t0 = time.perf_counter()
            runner.infer(sample_inp, copy_outputs=True)
            t1 = time.perf_counter()
            total_frames += 1
            buckets.append((t1 - t_start, (t1 - t0) * 1000.0))
            if t1 - t_start >= soak_sec:
                break

        soak_elapsed = buckets[-1][0]
        soak_fps = total_frames / soak_elapsed
        first5 = [ms for el, ms in buckets if el <= 5.0]
        last5 = [ms for el, ms in buckets if el >= soak_elapsed - 5.0]
        f5_fps = 1000.0 / float(np.mean(first5)) if first5 else soak_fps
        l5_fps = 1000.0 / float(np.mean(last5)) if last5 else soak_fps
        print(
            f"  Soak ({total_frames} frames in {soak_elapsed:.1f}s): "
            f"avg={soak_fps:.1f} FPS | first 5s={f5_fps:.1f} FPS | last 5s={l5_fps:.1f} FPS"
        )

        _, free_peak_check, total = cudart.cudaMemGetInfo()
        used_end_mb = (total - free_peak_check) / (1024 * 1024)

        return {
            "label": label,
            "engine_file": engine_path.name,
            "engine_size_mb": round(size_mb, 2),
            "load_ms": round(runner.load_ms, 1),
            "vram_delta_mb": round(runner.mem_delta_mb, 1),
            "vram_used_after_mb": round(runner.mem_used_after_mb, 1),
            "vram_used_end_mb": round(used_end_mb, 1),
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(med_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": round(fps, 1),
            "soak_frames": total_frames,
            "soak_avg_fps": round(soak_fps, 1),
            "soak_first5_fps": round(f5_fps, 1),
            "soak_last5_fps": round(l5_fps, 1),
            "accuracy": acc,
        }
    finally:
        runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT gmr_head engines")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--engines", nargs="*", default=["fp16", "int8"])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--soak-sec", type=float, default=20.0)
    args = parser.parse_args()

    ref_path = args.cache_dir / "tflite_ref.npz"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing {ref_path}; run convert_gmr_to_onnx.py first.")
    ref_npz = dict(np.load(ref_path))

    results = []
    for tag in args.engines:
        engine_path = args.cache_dir / f"gmr_head_{tag}.engine"
        if not engine_path.exists():
            print(f"Skipping missing engine: {engine_path}")
            continue
        results.append(
            benchmark_engine(
                f"TRT {tag.upper()}",
                engine_path,
                ref_npz,
                warmup=args.warmup,
                iters=args.iters,
                soak_sec=args.soak_sec,
            )
        )

    out_json = args.cache_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_json}")


if __name__ == "__main__":
    main()
