"""
Build TensorRT 11.5 strongly-typed engines for `gmr_head`:
  1. Mixed-precision FP16 (`gmr_head_fp16.onnx` -> `gmr_head_fp16.engine`)
     - Entire ViT-Large + cross-attention decoder in FP16
     - Final 4 regression heads + 6D-rotation / softplus-Z decode in FP32
  2. With --mode int8: plain INT8+FP16 (`gmr_head_int8_qdq.onnx` -> `gmr_head_int8.engine`)
     - The rejected baseline of the ablation in docs/tensorrt-optimization.md, kept for comparison.
       It misses the INT8 accuracy limits. Use build_smoothquant_int8.py for a usable INT8 engine.
     - 240 heavy backbone/decoder FC MatMuls quantized to symmetric per-channel INT8 (Q/DQ)
     - Attention BMM, LayerNorm, Softmax, Gelu, Conv, residuals in FP16
     - Final 4 regression heads + 6D-rotation / softplus-Z decode in FP32

Note: TensorRT 11.5 is strictly strongly-typed (no legacy IInt8EntropyCalibrator2
or BuilderFlag.FP16/INT8), so precision is encoded directly in the ONNX graph.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from ._common import default_cache_root, invalidate, is_fresh, mark_fresh, save_onnx_external
from .evaluate_accuracy import add_check_args, build_checked_engine
from .sample_frames import collect_calib_frames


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

    frames = collect_calib_frames(252, calib_frames)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TensorRT FP16 and INT8 engines for gmr_head")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_root() / "gmr_head")
    parser.add_argument("--mode", choices=["all", "fp16", "int8"], default="fp16")
    parser.add_argument("--workspace-mb", type=int, default=1024)
    parser.add_argument("--calib-frames", type=int, default=48, help="Only for --mode int8")
    parser.add_argument("--calib-method", choices=["percentile", "minmax"], default="percentile")
    parser.add_argument("--quantize-bmm", action="store_true")
    parser.add_argument("--skip-onnx-gen", action="store_true", help="Reuse the FP16/INT8 ONNX if it is up to date")
    parser.add_argument("--onnx-only", action="store_true", help="Write the ONNX files without building engines")
    add_check_args(parser)
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    fp32_onnx = cache_dir / "gmr_head_fp32.onnx"
    code = Path(__file__)
    if not fp32_onnx.exists():
        raise SystemExit(f"Missing {fp32_onnx}; run convert_gmr_to_onnx.py first.")

    def build(tag: str, precision: str, onnx_path: Path, settings: dict, make_onnx) -> None:
        engine_path = cache_dir / f"gmr_head_{tag}.engine"
        sources = [fp32_onnx, code]
        if args.skip_onnx_gen and is_fresh(onnx_path, sources, settings):
            print(f"Reusing {onnx_path.name}: its FP32 source and settings are unchanged.")
        else:
            invalidate(onnx_path)
            make_onnx()
            mark_fresh(onnx_path, sources, settings)
        if not args.onnx_only:
            build_checked_engine(onnx_path, engine_path, "gmr", precision, cache_dir, args.workspace_mb, args)

    if args.mode in ("all", "fp16"):
        fp16_onnx = cache_dir / "gmr_head_fp16.onnx"
        build("fp16", "fp16", fp16_onnx, {}, lambda: convert_backbone_to_fp16(fp32_onnx, fp16_onnx))

    if args.mode in ("all", "int8"):
        qdq_onnx = cache_dir / "gmr_head_int8_qdq.onnx"
        options = {
            "calib_frames": args.calib_frames,
            "quantize_bmm": args.quantize_bmm,
            "calib_method": args.calib_method,
        }
        build("int8", "int8", qdq_onnx, options, lambda: build_int8_qdq_onnx(fp32_onnx, qdq_onnx, cache_dir, **options))


if __name__ == "__main__":
    main()
