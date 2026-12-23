#!/usr/bin/env python3
"""
Build TensorRT 11.5 strongly-typed engines for `gmr_head`:
  1. Mixed-precision FP16 (`gmr_head_fp16.onnx` -> `gmr_head_fp16.engine`)
     - Entire ViT-Large + cross-attention decoder in FP16
     - Final 4 regression heads + 6D-rotation / softplus-Z decode in FP32
  2. Mixed-precision INT8+FP16 (`gmr_head_int8_qdq.onnx` -> `gmr_head_int8.engine`)
     - 240 heavy backbone/decoder FC MatMuls quantized to symmetric per-channel INT8 (Q/DQ)
     - Attention BMM, LayerNorm, Softmax, Gelu, Conv, residuals in FP16
     - Final 4 regression heads + 6D-rotation / softplus-Z decode in FP32

Note: TensorRT 11.5 is strictly strongly-typed (no legacy IInt8EntropyCalibrator2
or BuilderFlag.FP16/INT8), so precision is encoded directly in the ONNX graph.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import tensorrt as trt


def default_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache" / "gmr_head"
    return Path.home() / ".cache" / "gnm-native-cache" / "gmr_head"


def save_onnx_external(model: onnx.ModelProto, onnx_path: Path) -> None:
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
    print(
        f"  Saved {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) + "
        f"{data_name} ({data_path.stat().st_size / 1e6:.2f} MB)"
    )


def find_head_subgraph(model: onnx.ModelProto) -> tuple[set[int], list[str], set[str]]:
    """
    Identify the 4 final regression head MatMuls (output dims 24, 3, 253, 383)
    and all downstream nodes so we can keep the final head in FP32.
    Returns: (head_node_indices, head_entry_tensors, head_fc_names)
    """
    inits = {t.name: t for t in model.graph.initializer}
    producers: dict[str, int] = {}
    consumers: dict[str, list[int]] = {}
    for i, n in enumerate(model.graph.node):
        for o in n.output:
            if o:
                producers[o] = i
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(i)

    # Last 4 FC MatMuls in graph order
    fc_indices = [
        i
        for i, n in enumerate(model.graph.node)
        if n.op_type == "MatMul" and n.input[1] in inits
    ]
    head_fc_indices = fc_indices[-4:]
    head_fc_names = {model.graph.node[i].name for i in head_fc_indices}

    # BFS downstream from head FC nodes
    head_nodes: set[int] = set(head_fc_indices)
    queue = list(head_fc_indices)
    while queue:
        idx = queue.pop()
        for o in model.graph.node[idx].output:
            for c in consumers.get(o, []):
                if c not in head_nodes:
                    head_nodes.add(c)
                    queue.append(c)

    # Dynamic inputs entering head_nodes from outside head_nodes
    entry_tensors: list[str] = []
    seen: set[str] = set()
    for idx in sorted(head_nodes):
        for inp in model.graph.node[idx].input:
            if not inp or inp in inits or inp in seen:
                continue
            p = producers.get(inp)
            if p is not None and p not in head_nodes:
                entry_tensors.append(inp)
                seen.add(inp)

    return head_nodes, entry_tensors, head_fc_names


def convert_backbone_to_fp16(
    fp32_onnx_path: Path,
    out_onnx_path: Path,
    skip_qdq_scale_cast: bool = False,
) -> tuple[list[str], set[str]]:
    """
    Convert all non-head FLOAT tensors/weights to FLOAT16 while keeping the
    4 final regression heads + 6D-rotation/softplus-Z decode in FLOAT32.
    Also works on Q/DQ models (keeps QuantizeLinear/DequantizeLinear intact).
    """
    print(f"Converting backbone to FP16: {fp32_onnx_path.name} -> {out_onnx_path.name} ...")
    model = onnx.load(str(fp32_onnx_path), load_external_data=True)
    head_nodes, entry_tensors, head_fc_names = find_head_subgraph(model)
    print(
        f"  Keeping {len(head_nodes)} head nodes in FP32 "
        f"(heads: {sorted(head_fc_names)}, entries: {entry_tensors})"
    )

    inits = {t.name: t for t in model.graph.initializer}

    # Which initializers are ONLY consumed by head_nodes?
    init_consumers: dict[str, list[int]] = {}
    for i, n in enumerate(model.graph.node):
        for inp in n.input:
            if inp in inits:
                init_consumers.setdefault(inp, []).append(i)

    # Initializers consumed by Q/DQ nodes (scales/zero_points/int8 weights)
    qdq_ops = {"QuantizeLinear", "DequantizeLinear"}
    qdq_scale_inits: set[str] = set()
    for n in model.graph.node:
        if n.op_type in qdq_ops and len(n.input) >= 2 and n.input[1] in inits:
            qdq_scale_inits.add(n.input[1])

    # Cast FLOAT initializers to FLOAT16 if used outside head_nodes
    new_inits: list[onnx.TensorProto] = []
    cast_init_names: set[str] = set()
    for t in model.graph.initializer:
        cs = init_consumers.get(t.name, [])
        head_only = cs and all(c in head_nodes for c in cs)
        if t.data_type == TensorProto.FLOAT and not head_only:
            if skip_qdq_scale_cast and t.name in qdq_scale_inits:
                new_inits.append(t)
                continue
            arr = numpy_helper.to_array(t)
            # Guard against overflow to inf
            arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr16, name=t.name))
            cast_init_names.add(t.name)
        else:
            new_inits.append(t)

    # Create Cast(FP16->FP32) bridge nodes at head entry boundaries
    new_nodes: list[onnx.NodeProto] = []
    head_bridge_map: dict[str, str] = {}
    for et in entry_tensors:
        bridge = f"{et}_to_fp32"
        head_bridge_map[et] = bridge

    bridge_emitted: set[str] = set()
    for i, n in enumerate(model.graph.node):
        if i in head_nodes:
            # Rewrite entry inputs to their FP32 bridge names
            new_ins = [head_bridge_map.get(inp, inp) for inp in n.input]
            cloned = helper.make_node(
                n.op_type,
                new_ins,
                list(n.output),
                name=n.name,
                domain=n.domain,
            )
            cloned.attribute.extend(n.attribute)
            new_nodes.append(cloned)
            continue

        # Backbone Cast from UINT8 color_image -> FLOAT -> change to FLOAT16!
        if n.op_type == "Cast":
            to_attr = next((a for a in n.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT:
                new_nodes.append(
                    helper.make_node(
                        "Cast",
                        list(n.input),
                        list(n.output),
                        name=n.name,
                        to=TensorProto.FLOAT16,
                    )
                )
            else:
                new_nodes.append(n)
        else:
            new_nodes.append(n)

        # If this node produces a head entry tensor, emit the Cast(FP32) bridge right after it
        for o in n.output:
            if o in head_bridge_map and o not in bridge_emitted:
                new_nodes.append(
                    helper.make_node(
                        "Cast",
                        [o],
                        [head_bridge_map[o]],
                        name=f"BridgeFP32_{o}",
                        to=TensorProto.FLOAT,
                    )
                )
                bridge_emitted.add(o)

    # Clear value_info so shape inference recomputes cleanly for mixed FP16/FP32
    graph = helper.make_graph(
        new_nodes,
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output),
        initializer=new_inits,
    )
    out_model = helper.make_model(
        graph,
        producer_name=model.producer_name,
        opset_imports=list(model.opset_import),
    )
    out_model.ir_version = model.ir_version

    print(f"  Cast {len(cast_init_names)} FLOAT32 initializers -> FLOAT16")
    save_onnx_external(out_model, out_onnx_path)
    del model, out_model

    print("  Validating with onnx.checker.check_model...")
    onnx.checker.check_model(str(out_onnx_path))
    print("  ONNX checker PASSED!")
    return entry_tensors, head_fc_names


def collect_calibration_frames(max_frames: int = 80) -> list[np.ndarray]:
    """
    Collect diverse 252x252 UINT8 RGB calibration crops from bundled samples
    (clip_01.mp4 + image_01.jpg + image_03.jpg) with light scale/flip/brightness jitter.
    """
    raw_crops: list[np.ndarray] = []

    # 1. Sample images with multi-crop + flip + brightness variants
    for p in [Path("public/samples/image_01.jpg"), Path("public/samples/image_03.jpg")]:
        if not p.exists():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        base = min(h, w)
        for scale in [1.0, 0.88, 0.78]:
            side = int(base * scale)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            crop = cv2.resize(rgb[y0 : y0 + side, x0 : x0 + side], (252, 252), interpolation=cv2.INTER_LINEAR)
            raw_crops.append(crop)
            raw_crops.append(cv2.flip(crop, 1))

    # 2. Evenly spaced frames from clip_01.mp4
    vid_path = Path("public/samples/clip_01.mp4")
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in range(total):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            side = min(h, w)
            # Slightly varied vertical framing to cover head translation
            y_off = int((h - side) * (0.25 if idx % 3 == 0 else (0.5 if idx % 3 == 1 else 0.7)))
            x_off = (w - side) // 2
            crop = cv2.resize(rgb[y_off : y_off + side, x_off : x_off + side], (252, 252), interpolation=cv2.INTER_LINEAR)
            raw_crops.append(crop)
        cap.release()

    if not raw_crops:
        raise RuntimeError("No calibration images/video found under public/samples/")

    # Subsample evenly to max_frames
    if len(raw_crops) > max_frames:
        idxs = np.linspace(0, len(raw_crops) - 1, max_frames, dtype=int)
        selected = [raw_crops[i] for i in idxs]
    else:
        selected = raw_crops

    # Add light brightness/contrast variation to half of frames for activation range coverage
    rng = np.random.default_rng(42)
    out: list[np.ndarray] = []
    for i, c in enumerate(selected):
        if i % 4 == 3:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-12.0, 12.0))
            c = np.clip(c.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        out.append(c[None, ...])
    return out


def build_int8_qdq_onnx(
    fp32_onnx_path: Path,
    out_qdq_fp16_onnx: Path,
    cache_dir: Path,
    calib_frames: int = 48,
    quantize_bmm: bool = False,
    calib_method: str = "percentile",
) -> None:
    """
    Generate a mixed-precision INT8 (per-channel symmetric Q/DQ) + FP16 backbone
    + FP32 head ONNX model ready for TensorRT 11.5 strongly-typed compilation.
    """
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    model = onnx.load(str(fp32_onnx_path), load_external_data=False)
    inits = {t.name for t in model.graph.initializer}
    _, _, head_fc_names = find_head_subgraph(model)

    nodes_to_exclude: list[str] = []
    fc_count = 0
    for n in model.graph.node:
        if n.op_type == "MatMul":
            is_fc = n.input[1] in inits
            if n.name in head_fc_names:
                nodes_to_exclude.append(n.name)
            elif not is_fc and not quantize_bmm:
                nodes_to_exclude.append(n.name)
            else:
                fc_count += 1
    del model

    print(
        f"INT8 Q/DQ plan: quantizing {fc_count} MatMul nodes "
        f"(excluding {len(nodes_to_exclude)} MatMul nodes: 4 heads"
        + ("" if quantize_bmm else " + 86 attention BMMs")
        + ")..."
    )

    frames = collect_calibration_frames(max_frames=calib_frames)
    print(f"  Prepared {len(frames)} calibration crops (252x252 UINT8 RGB)")

    class GmrCalibReader(CalibrationDataReader):
        def __init__(self, data: list[np.ndarray]):
            self._iter = iter({"color_image": x} for x in data)

        def get_next(self):
            return next(self._iter, None)

    qdq_fp32_path = cache_dir / "gmr_head_int8_qdq_fp32.onnx"
    qdq_fp32_data = cache_dir / "gmr_head_int8_qdq_fp32.onnx.data"
    if qdq_fp32_data.exists():
        qdq_fp32_data.unlink()

    method = CalibrationMethod.Percentile if calib_method == "percentile" else CalibrationMethod.MinMax
    t0 = time.perf_counter()
    print(f"  Running onnxruntime quantize_static (QDQ, QInt8 symmetric, per_channel=True, method={calib_method})...")
    extra_opts = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "QDQKeepRemovableActivations": False,
        "DisableShapeInference": True,
    }
    if method == CalibrationMethod.Percentile:
        extra_opts["CalibPercentile"] = 99.99

    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(qdq_fp32_path),
        calibration_data_reader=GmrCalibReader(frames),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=nodes_to_exclude,
        calibrate_method=method,
        use_external_data_format=True,
        extra_options=extra_opts,
    )
    print(f"  Static Q/DQ quantization finished in {time.perf_counter() - t0:.1f}s")

    # Convert remaining non-head, non-QDQ-scale FLOAT32 ops/weights to FLOAT16 for max RTX 3050 speed
    # NOTE: Check if TensorRT 11.5 prefers FP16 scales with FP16 activations on Q/DQ!
    # We'll keep Q/DQ scales matching activation dtype (FP16).
    convert_backbone_to_fp16(qdq_fp32_path, out_qdq_fp16_onnx, skip_qdq_scale_cast=False)


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    workspace_mb: int = 1024,
    enable_tf32: bool = True,
) -> float:
    """
    Compile an ONNX model into a TensorRT 11.5 strongly-typed engine (.engine)
    with capped builder workspace for 4 GB laptop GPUs.
    """
    print(f"\nBuilding TensorRT 11.5 engine: {onnx_path.name} -> {engine_path.name} (workspace={workspace_mb} MiB)...")
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TRT 11.5: strongly typed by default
    parser = trt.OnnxParser(network, logger)

    ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errors))

    print(f"  Parsed network: {network.num_layers} layers, {network.num_inputs} inputs, {network.num_outputs} outputs")
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"    IN  {inp.name}: {inp.dtype} {tuple(inp.shape)}")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"    OUT {out.name}: {out.dtype} {tuple(out.shape)}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    if not enable_tf32 and hasattr(trt.BuilderFlag, "TF32"):
        config.clear_flag(trt.BuilderFlag.TF32)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build engine for {onnx_path}")

    engine_path.write_bytes(serialized)
    elapsed = time.perf_counter() - t0
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"  Built {engine_path.name} in {elapsed:.1f}s ({size_mb:.2f} MB)")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TensorRT FP16 and INT8 engines for gmr_head")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--mode", choices=["all", "fp16", "int8"], default="all")
    parser.add_argument("--workspace-mb", type=int, default=1024)
    parser.add_argument("--calib-frames", type=int, default=48)
    parser.add_argument("--calib-method", choices=["percentile", "minmax"], default="percentile")
    parser.add_argument("--quantize-bmm", action="store_true")
    parser.add_argument("--skip-onnx-gen", action="store_true")
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    fp32_onnx = cache_dir / "gmr_head_fp32.onnx"
    fp16_onnx = cache_dir / "gmr_head_fp16.onnx"
    fp16_engine = cache_dir / "gmr_head_fp16.engine"
    int8_qdq_onnx = cache_dir / "gmr_head_int8_qdq.onnx"
    int8_engine = cache_dir / "gmr_head_int8.engine"

    if args.mode in ("all", "fp16"):
        if not args.skip_onnx_gen or not fp16_onnx.exists():
            convert_backbone_to_fp16(fp32_onnx, fp16_onnx)
        build_trt_engine(fp16_onnx, fp16_engine, workspace_mb=args.workspace_mb)

    if args.mode in ("all", "int8"):
        if not args.skip_onnx_gen or not int8_qdq_onnx.exists():
            build_int8_qdq_onnx(
                fp32_onnx,
                int8_qdq_onnx,
                cache_dir,
                calib_frames=args.calib_frames,
                quantize_bmm=args.quantize_bmm,
                calib_method=args.calib_method,
            )
        build_trt_engine(int8_qdq_onnx, int8_engine, workspace_mb=args.workspace_mb)


if __name__ == "__main__":
    main()
