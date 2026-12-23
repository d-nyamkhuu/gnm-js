#!/usr/bin/env python3
"""
Fast GPU-side SmoothQuant + per-channel symmetric INT8 (Q/DQ) builder for
TensorRT 11.5 FlashAttention ONNX models (`gmr_head` & `glr_head_large`).

Phase 1 (--calibrate):
  Attaches `ReduceMax(Abs(x), axes=[0, 1])` outputs for every unique FC MatMul
  input tensor, compiles a temporary TRT FP16 engine, runs ~96 diverse frames on
  the RTX 3050 in a few seconds, and saves per-channel activation absmax stats
  to `calib_stats.npz` (reusable for instant alpha/sensitivity tuning!).

Phase 2 (--build):
  Applies exact SmoothQuant migration:
      s_j = (max|X_j|^alpha) / (max|W_{j,:}|^(1-alpha))
  - Folds `1/s` directly into `LayerNormalization` (gamma, beta) when possible
    (zero extra ops!); otherwise inserts a lightweight `Mul(x, 1/s)`.
  - Pre-quantizes weights to per-channel symmetric `INT8` (axis=1) in FP32.
  - Emits explicit `QuantizeLinear`/`DequantizeLinear` (symmetric `QInt8`)
    for selected FC MatMuls while keeping FlashAttention, LayerNorm, Softmax,
    GELU, Conv, and the final regression/decode heads in FP16/FP32.
  - Compiles to a TensorRT 11.5 strongly-typed `.engine` and benchmarks
    accuracy vs. `tflite_ref.npz`, latency/FPS, and VRAM!
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def collect_calib_frames(roi_size: int, padding_mode: str, max_frames: int = 96) -> list[np.ndarray]:
    """Diverse RGB uint8 crops from clip_01.mp4 + image_01.jpg + image_03.jpg."""
    raw_crops: list[np.ndarray] = []
    border = cv2.BORDER_CONSTANT if padding_mode == "constant" else cv2.BORDER_REPLICATE

    def crop_sq(rgb: np.ndarray, scale: float, y_frac: float = 0.5) -> np.ndarray:
        h, w = rgb.shape[:2]
        side = int(min(h, w) * scale)
        x0 = (w - side) // 2
        y0 = int((h - side) * y_frac)
        x1, y1 = x0 + side, y0 + side
        pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
        patch = rgb[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
        if pl or pt or pr or pb:
            patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, border)
        return cv2.resize(patch, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)

    for p in (Path("public/samples/image_01.jpg"), Path("public/samples/image_03.jpg")):
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for s in (1.15, 1.0, 0.88, 0.78):
            c = crop_sq(rgb, s)
            raw_crops.append(c)
            raw_crops.append(cv2.flip(c, 1))

    vid_path = Path("public/samples/clip_01.mp4")
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in range(total):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yf = 0.25 if idx % 3 == 0 else (0.5 if idx % 3 == 1 else 0.7)
            c = crop_sq(rgb, 1.0 if idx % 2 == 0 else 0.9, y_frac=yf)
            raw_crops.append(c)
            if idx % 3 == 0:
                raw_crops.append(cv2.flip(c, 1))
        cap.release()

    if not raw_crops:
        raise RuntimeError("No calibration media under public/samples/")
    if len(raw_crops) > max_frames:
        idxs = np.linspace(0, len(raw_crops) - 1, max_frames, dtype=int)
        selected = [raw_crops[i] for i in idxs]
    else:
        selected = raw_crops

    rng = np.random.default_rng(123)
    out: list[np.ndarray] = []
    for i, c in enumerate(selected):
        if i % 4 == 3:
            c = np.clip(c.astype(np.float32) * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-12, 12)), 0, 255).astype(np.uint8)
        out.append(np.ascontiguousarray(c[None, ...], dtype=np.uint8))
    return out


def identify_quantizable_fcs(model: onnx.ModelProto, min_cols: int = 64) -> tuple[list[int], dict[str, list[int]]]:
    """
    Identify heavy backbone/decoder FC MatMuls (excluding final regression heads,
    tiny coord delta heads `[1024, 2]` / `[1024, 1]`, and dynamic attention BMMs).
    Returns: (fc_node_indices, input_tensor -> [fc_node_indices])
    """
    inits = {t.name: t for t in model.graph.initializer}
    producers = {o: n for n in model.graph.node for o in n.output if o}
    fc_indices: list[int] = []
    by_input: dict[str, list[int]] = collections.defaultdict(list)
    for i, n in enumerate(model.graph.node):
        if n.op_type != "MatMul" or n.input[1] not in inits:
            continue
        w_dims = list(inits[n.input[1]].dims)
        if len(w_dims) != 2 or w_dims[1] < min_cols:
            continue
        # Skip final FP32 head projections (fed by BridgeFP32 Cast nodes)
        pn = producers.get(n.input[0])
        if pn is not None and pn.op_type == "Cast":
            continue
        fc_indices.append(i)
        by_input[n.input[0]].append(i)
    return fc_indices, dict(by_input)


def save_onnx_ext(model: onnx.ModelProto, onnx_path: Path) -> None:
    data_name = onnx_path.name + ".data"
    data_path = onnx_path.parent / data_name
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )


def run_gpu_calibration(
    flash_onnx: Path,
    stats_path: Path,
    roi_size: int,
    padding_mode: str,
    input_name: str,
    num_frames: int = 96,
    workspace_mb: int = 1280,
) -> None:
    import tensorrt as trt
    from cuda.bindings import runtime as cudart

    print(f"=== GPU Per-Channel Calibration: {flash_onnx.name} ===")
    model = onnx.load(str(flash_onnx), load_external_data=True)
    fc_indices, by_input = identify_quantizable_fcs(model)
    unique_inputs = sorted(by_input.keys())
    inits = {t.name: t for t in model.graph.initializer}
    print(f"  Monitoring {len(unique_inputs)} unique FC input tensors ({len(fc_indices)} FC MatMuls)...")

    # Infer channel count K for each unique input directly from its consumer weight dims[0]
    k_dims: dict[str, int] = {}
    for inp_name, idxs in by_input.items():
        w_t = inits[model.graph.node[idxs[0]].input[1]]
        k_dims[inp_name] = int(w_t.dims[0])

    # Collect per-channel absmax for unique FC inputs AND scalar absmax for FC outputs (for out_qdq!)
    extra_nodes = []
    extra_outputs = []
    safe_map: dict[str, str] = {}
    out_safe_map: dict[str, str] = {}
    axes_0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="__calib_axes_0")
    new_inits = list(model.graph.initializer) + [axes_0]
    for idx, tname in enumerate(unique_inputs):
        k = k_dims[tname]
        sh_name = f"__calib_sh_{idx}"
        new_inits.append(numpy_helper.from_array(np.array([-1, k], dtype=np.int64), name=sh_name))
        flat_out = f"__calib_flat_{idx}"
        abs_out = f"__calib_abs_{idx}"
        max_out = f"__calib_max_{idx}"
        extra_nodes.append(helper.make_node("Reshape", [tname, sh_name], [flat_out], name=f"__cal_rs_{idx}"))
        extra_nodes.append(helper.make_node("Abs", [flat_out], [abs_out], name=f"__cal_abs_{idx}"))
        extra_nodes.append(helper.make_node("ReduceMax", [abs_out, "__calib_axes_0"], [max_out], name=f"__cal_max_{idx}", keepdims=0))
        extra_outputs.append(helper.make_tensor_value_info(max_out, TensorProto.FLOAT16, [k]))
        safe_map[max_out] = tname

    fc_out_names = [model.graph.node[fi].output[0] for fi in fc_indices]
    for idx, oname in enumerate(fc_out_names):
        o_abs = f"__calib_oabs_{idx}"
        o_max = f"__calib_omax_{idx}"
        extra_nodes.append(helper.make_node("Abs", [oname], [o_abs], name=f"__cal_oabs_{idx}"))
        extra_nodes.append(helper.make_node("ReduceMax", [o_abs], [o_max], name=f"__cal_omax_{idx}", keepdims=0))
        extra_outputs.append(helper.make_tensor_value_info(o_max, TensorProto.FLOAT16, []))
        out_safe_map[o_max] = oname

    g = helper.make_graph(
        list(model.graph.node) + extra_nodes,
        model.graph.name + "_calib",
        list(model.graph.input),
        list(model.graph.output) + extra_outputs,
        initializer=new_inits,
    )
    cal_model = helper.make_model(g, opset_imports=list(model.opset_import))
    cal_model.ir_version = model.ir_version

    tmp_onnx = stats_path.parent / "_tmp_calib.onnx"
    save_onnx_ext(cal_model, tmp_onnx)
    del model, cal_model

    t0 = time.perf_counter()
    print("  Building temporary TRT calibration engine...")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(tmp_onnx)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("Calib parse failed:\n" + "\n".join(errs))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("Failed to build temporary calibration engine")
    print(f"  Calib engine built in {time.perf_counter() - t0:.1f}s")
    del parser, net, cfg, builder

    # Remove tmp ONNX right away to save disk (best-effort on Windows)
    for tmp_f in (tmp_onnx, stats_path.parent / "_tmp_calib.onnx.data"):
        try:
            tmp_f.unlink(missing_ok=True)
        except OSError:
            pass

    from _common import check_cuda

    # Execute on RTX 3050 across calibration frames
    frames = collect_calib_frames(roi_size, padding_mode, max_frames=num_frames)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(ser)
    ctx = engine.create_execution_context()
    err, stream = cudart.cudaStreamCreate()
    check_cuda(err, "cudaStreamCreate")

    io = {}
    ptrs = []
    for i in range(engine.num_io_tensors):
        nm = engine.get_tensor_name(i)
        sh = tuple(int(d) for d in engine.get_tensor_shape(nm))
        dt = np.dtype(trt.nptype(engine.get_tensor_dtype(nm)))
        hb = np.empty(sh, dtype=dt)
        err, dp = cudart.cudaMalloc(hb.nbytes)
        check_cuda(err, f"cudaMalloc({nm})")
        ctx.set_tensor_address(nm, dp)
        io[nm] = (dp, hb, engine.get_tensor_mode(nm))
        ptrs.append(dp)

    per_tensor_frames: dict[str, list[np.ndarray]] = {tname: [] for tname in unique_inputs}
    per_out_max: dict[str, float] = {oname: 0.0 for oname in fc_out_names}

    t_run = time.perf_counter()
    dev_in, host_in, _ = io[input_name]
    for fr in frames:
        np.copyto(host_in, fr)
        check_cuda(cudart.cudaMemcpyAsync(dev_in, host_in.ctypes.data, host_in.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream), "H2D")
        if not ctx.execute_async_v3(stream):
            raise RuntimeError("Calib execute_async_v3 failed")
        for out_nm in safe_map:
            dp, hb, _ = io[out_nm]
            check_cuda(cudart.cudaMemcpyAsync(hb.ctypes.data, dp, hb.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream), f"D2H({out_nm})")
        for out_nm in out_safe_map:
            dp, hb, _ = io[out_nm]
            check_cuda(cudart.cudaMemcpyAsync(hb.ctypes.data, dp, hb.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream), f"D2H({out_nm})")
        check_cuda(cudart.cudaStreamSynchronize(stream), "cudaStreamSynchronize")
        for out_nm, tname in safe_map.items():
            arr = io[out_nm][1].astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=0.0)
            per_tensor_frames[tname].append(arr)
        for out_nm, oname in out_safe_map.items():
            val = float(io[out_nm][1].astype(np.float32))
            if np.isfinite(val):
                per_out_max[oname] = max(per_out_max[oname], min(val, 65000.0))

    print(f"  Ran {len(frames)} frames on RTX 3050 in {time.perf_counter() - t_run:.2f}s!")

    # Cleanup CUDA
    for p in ptrs:
        cudart.cudaFree(p)
    cudart.cudaStreamDestroy(stream)
    del ctx, engine, runtime

    # Save absmax AND 99th-percentile per-channel max across frames
    dump: dict[str, np.ndarray] = {}
    ratios = []
    for tname in unique_inputs:
        mat = np.stack(per_tensor_frames[tname], axis=0)  # [N, K]
        dump[f"max__{tname}"] = np.max(mat, axis=0)
        dump[f"p99__{tname}"] = np.percentile(mat, 99.0, axis=0).astype(np.float32)
        cmax = dump[f"max__{tname}"]
        med = float(np.median(cmax)) + 1e-6
        ratios.append((float(np.max(cmax)) / med, float(np.max(cmax)), tname))
    for oname, omax in per_out_max.items():
        dump[f"omax__{oname}"] = np.array(max(omax, 1e-4), dtype=np.float32)

    np.savez(stats_path, **dump)
    print(f"  Saved stats -> {stats_path}")
    print("  Top 10 highest outlier-ratio activation tensors (max_c / median_c):")
    for ratio, mx, tn in sorted(ratios, reverse=True)[:10]:
        print(f"    ratio={ratio:7.1f}x  max={mx:8.2f}  {tn}")


def build_smoothquant_engine(
    flash_onnx: Path,
    stats_path: Path,
    out_onnx: Path,
    out_engine: Path,
    alpha: float = 0.5,
    skip_gelu_fc2: bool = False,
    skip_o_proj: bool = False,
    max_outlier_skip: float = 0.0,
    use_p99: bool = False,
    workspace_mb: int = 1280,
) -> None:
    import tensorrt as trt

    print(
        f"\n=== Building SmoothQuant INT8 Q/DQ ({flash_onnx.name} -> {out_engine.name}) ===\n"
        f"  alpha={alpha} skip_gelu_fc2={skip_gelu_fc2} skip_o_proj={skip_o_proj} "
        f"max_outlier_skip={max_outlier_skip} use_p99={use_p99}"
    )
    stats = dict(np.load(stats_path))
    model = onnx.load(str(flash_onnx), load_external_data=True)
    nodes = list(model.graph.node)
    inits_map: dict[str, onnx.TensorProto] = {t.name: t for t in model.graph.initializer}
    init_arrays: dict[str, np.ndarray] = {}

    def get_init_f32(name: str) -> np.ndarray:
        if name not in init_arrays:
            init_arrays[name] = numpy_helper.to_array(inits_map[name]).astype(np.float32)
        return init_arrays[name]

    producers: dict[str, int] = {o: i for i, n in enumerate(nodes) for o in n.output if o}
    consumers: dict[str, list[int]] = collections.defaultdict(list)
    for i, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                consumers[inp].append(i)

    fc_indices, by_input = identify_quantizable_fcs(model)

    # Filter which FC inputs get quantized to INT8
    quant_by_input: dict[str, list[int]] = {}
    skipped_reasons: collections.Counter[str] = collections.Counter()

    for inp_name, idxs in by_input.items():
        p_idx = producers.get(inp_name)
        p_op = nodes[p_idx].op_type if p_idx is not None else "INPUT"
        if skip_gelu_fc2 and p_op == "Gelu":
            skipped_reasons["gelu_fc2"] += len(idxs)
            continue
        if skip_o_proj and p_op == "Reshape":
            skipped_reasons["o_proj"] += len(idxs)
            continue
        key = ("p99__" if use_p99 else "max__") + inp_name
        act_max = stats[key]
        med = float(np.median(act_max)) + 1e-6
        ratio = float(np.max(act_max)) / med
        if max_outlier_skip > 0.0 and ratio > max_outlier_skip:
            skipped_reasons["outlier_ratio"] += len(idxs)
            continue
        quant_by_input[inp_name] = idxs

    total_q_fcs = sum(len(v) for v in quant_by_input.values())
    print(f"  Quantizing {total_q_fcs} / {len(fc_indices)} FC MatMuls ({len(quant_by_input)} unique inputs) | skipped={dict(skipped_reasons)}")

    # Track per-input scaling + optional LayerNorm folding
    qdq_input_nodes: dict[str, tuple[str, list[onnx.NodeProto]]] = {}  # orig_inp -> (qa_out_name, nodes_to_insert)
    quant_fc_nodes: dict[int, tuple[str, str, str, str, list[onnx.NodeProto]]] = {}  # fc_idx -> (qa_name, sa_name, zpa_name, w_dq_name, extra_nodes)
    new_inits_override: dict[str, onnx.TensorProto] = {}
    extra_inits: list[onnx.TensorProto] = []
    uid = 0

    def next_uid() -> int:
        nonlocal uid
        uid += 1
        return uid

    for inp_name, idxs in quant_by_input.items():
        key = ("p99__" if use_p99 else "max__") + inp_name
        act_max = np.maximum(stats[key].astype(np.float32), 1e-5)  # [K]

        # Joint per-input-channel max|W| across all quantized MatMuls sharing this input
        w_max = np.full(act_max.shape, 1e-5, dtype=np.float32)
        for fi in idxs:
            w_arr = get_init_f32(nodes[fi].input[1])
            w_max = np.maximum(w_max, np.max(np.abs(w_arr), axis=1))

        # SmoothQuant per-channel migration scale s_j
        if alpha > 0.0:
            s = (np.power(act_max, alpha) / np.power(w_max, 1.0 - alpha)).astype(np.float32)
            s = np.clip(s, 1e-2, 100.0)
            w_peak = float(np.max(w_max * s))
            if w_peak > 1e4:
                s *= (1e4 / w_peak)
        else:
            s = np.ones_like(act_max, dtype=np.float32)

        inv_s = (1.0 / s).astype(np.float32)
        smoothed_act_max = float(np.max(act_max * inv_s))
        scale_a = max(smoothed_act_max / 127.0, 1e-5)
        scale_a_f16 = np.float16(min(scale_a, 65000.0))

        # Fold inv_s directly into producing LayerNormalization when safe (zero extra ops!)
        p_idx = producers.get(inp_name)
        all_consumers_quant = all(c in idxs for c in consumers.get(inp_name, []))
        can_fold_ln = (
            alpha > 0.0
            and p_idx is not None
            and nodes[p_idx].op_type == "LayerNormalization"
            and all_consumers_quant
        )

        k_id = next_uid()
        sa_name = f"sq_sa_{k_id}"
        zpa_name = f"sq_zpa_{k_id}"
        extra_inits.append(numpy_helper.from_array(np.array(scale_a_f16, dtype=np.float16), name=sa_name))
        extra_inits.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=zpa_name))

        q_out = f"sq_qa_{k_id}"
        ins_nodes: list[onnx.NodeProto] = []

        if can_fold_ln and p_idx is not None:
            ln_node = nodes[p_idx]
            g_arr = get_init_f32(ln_node.input[1])
            b_arr = get_init_f32(ln_node.input[2])
            new_g = np.clip(g_arr * inv_s, -65000.0, 65000.0).astype(np.float16)
            new_b = np.clip(b_arr * inv_s, -65000.0, 65000.0).astype(np.float16)
            new_inits_override[ln_node.input[1]] = numpy_helper.from_array(new_g, name=ln_node.input[1])
            new_inits_override[ln_node.input[2]] = numpy_helper.from_array(new_b, name=ln_node.input[2])
            q_in = inp_name
        elif alpha > 0.0:
            invs_name = f"sq_invs_{k_id}"
            mul_out = f"sq_sm_{k_id}"
            extra_inits.append(
                numpy_helper.from_array(np.clip(inv_s, -65000.0, 65000.0).astype(np.float16), name=invs_name)
            )
            ins_nodes.append(helper.make_node("Mul", [inp_name, invs_name], [mul_out], name=f"SQ_Mul_{k_id}"))
            q_in = mul_out
        else:
            q_in = inp_name

        # Note: emit QuantizeLinear once per shared input; each consumer FC gets its OWN DequantizeLinear
        # (matches ORT QDQ format so TensorRT 11.5 cleanly lowers every MatMul to INT8 Tensor Cores!)
        ins_nodes.append(helper.make_node("QuantizeLinear", [q_in, sa_name, zpa_name], [q_out], name=f"SQ_Qa_{k_id}"))
        qdq_input_nodes[inp_name] = (q_out, ins_nodes)

        # Pre-quantize each consumer FC MatMul weight (per-channel symmetric INT8 along axis=1)
        for fi in idxs:
            w_name = nodes[fi].input[1]
            w_arr = get_init_f32(w_name)  # [K, N]
            w_smooth = w_arr * s[:, None]
            ch_max = np.maximum(np.max(np.abs(w_smooth), axis=0), 1e-6)
            scale_w = (ch_max / 127.0).astype(np.float32)
            w_q = np.clip(np.rint(w_smooth / scale_w[None, :]), -127, 127).astype(np.int8)

            wid = next_uid()
            wq_name = f"sq_wq_{wid}"
            sw_name = f"sq_sw_{wid}"
            zpw_name = f"sq_zpw_{wid}"
            w_dq_out = f"sq_dqw_{wid}"
            a_dq_out = f"sq_dqa_{wid}"

            mm_raw_out = f"sq_mmraw_{wid}"
            out_orig = nodes[fi].output[0]
            okey = f"omax__{out_orig}"
            out_nodes: list[onnx.NodeProto] = []
            if okey in stats:
                omax = max(float(stats[okey]), 1e-4)
                so_name = f"sq_so_{wid}"
                zpo_name = f"sq_zpo_{wid}"
                yq_name = f"sq_yq_{wid}"
                extra_inits.append(numpy_helper.from_array(np.array(np.float16(min(omax / 127.0, 65000.0)), dtype=np.float16), name=so_name))
                extra_inits.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=zpo_name))
                out_nodes = [
                    helper.make_node("MatMul", [a_dq_out, w_dq_out], [mm_raw_out], name=nodes[fi].name),
                    helper.make_node("QuantizeLinear", [mm_raw_out, so_name, zpo_name], [yq_name], name=f"SQ_Qo_{wid}"),
                    helper.make_node("DequantizeLinear", [yq_name, so_name, zpo_name], [out_orig], name=f"SQ_DQo_{wid}"),
                ]
            else:
                out_nodes = [helper.make_node("MatMul", [a_dq_out, w_dq_out], [out_orig], name=nodes[fi].name)]

            extra_inits.append(numpy_helper.from_array(w_q, name=wq_name))
            extra_inits.append(numpy_helper.from_array(np.clip(scale_w, 1e-7, 65000.0).astype(np.float16), name=sw_name))
            extra_inits.append(numpy_helper.from_array(np.zeros(w_arr.shape[1], dtype=np.int8), name=zpw_name))
            fc_extra = [
                helper.make_node("DequantizeLinear", [q_out, sa_name, zpa_name], [a_dq_out], name=f"SQ_DQa_{wid}"),
                helper.make_node("DequantizeLinear", [wq_name, sw_name, zpw_name], [w_dq_out], name=f"SQ_DQw_{wid}", axis=1),
            ]
            quant_fc_nodes[fi] = (a_dq_out, sa_name, zpa_name, w_dq_out, fc_extra + out_nodes)

    # Assemble new graph cleanly in topological order
    emitted_qdq: set[str] = set()
    new_nodes: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes):
        if i in quant_fc_nodes:
            orig_inp = n.input[0]
            if orig_inp not in emitted_qdq:
                _, ins_ns = qdq_input_nodes[orig_inp]
                new_nodes.extend(ins_ns)
                emitted_qdq.add(orig_inp)
            _, _, _, _, all_fc_ns = quant_fc_nodes[i]
            new_nodes.extend(all_fc_ns)
        else:
            new_nodes.append(n)
        for o in n.output:
            if o in qdq_input_nodes and o not in emitted_qdq:
                _, ins_ns = qdq_input_nodes[o]
                new_nodes.extend(ins_ns)
                emitted_qdq.add(o)

    # Keep only referenced initializers
    used = {inp for n in new_nodes for inp in n.input if inp}
    final_inits = []
    for t in model.graph.initializer:
        if t.name in used:
            final_inits.append(new_inits_override.get(t.name, t))
    for t in extra_inits:
        if t.name in used:
            final_inits.append(t)

    g = helper.make_graph(new_nodes, model.graph.name + "_sq_int8", list(model.graph.input), list(model.graph.output), initializer=final_inits)
    out_model = helper.make_model(g, producer_name="gnm-native-smoothquant", opset_imports=list(model.opset_import))
    out_model.ir_version = model.ir_version

    save_onnx_ext(out_model, out_onnx)
    data_sz = (out_onnx.parent / (out_onnx.name + ".data")).stat().st_size / 1e6
    print(f"  Saved {out_onnx.name} + external data ({data_sz:.1f} MB)")
    del model, out_model

    # Build TensorRT 11.5 strongly-typed engine
    print(f"  Compiling TensorRT 11.5 engine -> {out_engine.name} (workspace={workspace_mb} MiB)...")
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(out_onnx)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TRT ONNX parse failed:\n" + "\n".join(errs))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("TensorRT build failed")
    out_engine.write_bytes(ser)
    print(f"  Built {out_engine.name} in {time.perf_counter() - t0:.1f}s ({out_engine.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gmr", "glr"], required=True)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--num-frames", type=int, default=96)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--skip-gelu-fc2", action="store_true")
    parser.add_argument("--skip-o-proj", action="store_true")
    parser.add_argument("--max-outlier-skip", type=float, default=0.0)
    parser.add_argument("--use-p99", action="store_true")
    parser.add_argument("--workspace-mb", type=int, default=1280)
    parser.add_argument("--tag", default="sq_int8")
    args = parser.parse_args()

    from _common import default_cache_root

    root = default_cache_root()
    if args.model == "gmr":
        d = root / "gmr_head"
        flash_onnx = d / "gmr_head_fp16_flash.onnx"
        roi_size, pad_mode, in_name = 252, "replicate", "color_image"
        prefix = "gmr_head"
    else:
        d = root / "glr_head_large"
        flash_onnx = d / "glr_head_large_fp16_flash.onnx"
        roi_size, pad_mode, in_name = 448, "constant", "image"
        prefix = "glr_head_large"

    stats_path = d / "calib_stats.npz"
    out_onnx = d / f"{prefix}_{args.tag}.onnx"
    out_engine = d / f"{prefix}_{args.tag}.engine"

    if not args.calibrate and not args.build:
        print("Neither --calibrate nor --build specified; defaulting to --build.")
        args.build = True

    if args.calibrate or not stats_path.exists():
        run_gpu_calibration(flash_onnx, stats_path, roi_size, pad_mode, in_name, num_frames=args.num_frames, workspace_mb=args.workspace_mb)

    if args.build:
        build_smoothquant_engine(
            flash_onnx,
            stats_path,
            out_onnx,
            out_engine,
            alpha=args.alpha,
            skip_gelu_fc2=args.skip_gelu_fc2,
            skip_o_proj=args.skip_o_proj,
            max_outlier_skip=args.max_outlier_skip,
            use_p99=args.use_p99,
            workspace_mb=args.workspace_mb,
        )


if __name__ == "__main__":
    main()
