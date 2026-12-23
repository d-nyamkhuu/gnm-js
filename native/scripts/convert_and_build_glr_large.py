#!/usr/bin/env python3
"""
Convert Google's `glr_head_large/model.tflite` (v4.0, 448x448 -> 729 landmarks)
to clean FP32 ONNX (external data, fused LayerNormalization & opset-20 Gelu),
verify numerically against `ai_edge_litert`, cast backbone to FP16 (keeping the
final regression heads + unwarp/exp decode in FP32), and build a TensorRT 11.5
strongly-typed FP16 engine (`glr_head_large_fp16.engine`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from convert_gmr_to_onnx import (  # noqa: E402
    ACT_NONE,
    ACT_RELU,
    ACT_RELU6,
    ACT_RELU_N1_TO_1,
    TFL_BOOL,
    TFL_FLOAT16,
    TFL_FLOAT32,
    TFL_INT32,
    TFL_INT64,
    TFL_UINT8,
    TfliteMmapReader,
    calc_same_pads,
)


def default_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache" / "glr_head_large"
    return Path.home() / ".cache" / "gnm-native-cache" / "glr_head_large"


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


def convert_glr_to_onnx(tflite_path: Path) -> tuple[onnx.ModelProto, dict[str, int]]:
    reader = TfliteMmapReader(tflite_path)
    try:
        nodes: list[onnx.NodeProto] = []
        initializers: dict[str, onnx.TensorProto] = {}
        tensor_names: dict[int, str] = {}
        const_arrays: dict[int, np.ndarray] = {}
        uid = 0

        def next_name(prefix: str) -> str:
            nonlocal uid
            uid += 1
            return f"{prefix}_{uid}"

        def add_const(name: str, arr: np.ndarray) -> str:
            if name not in initializers:
                initializers[name] = numpy_helper.from_array(arr, name=name)
            return name

        def is_const(ti: int) -> bool:
            if ti in const_arrays:
                return True
            t = reader.tensors[ti]
            pb = reader.foff(t, 2)
            bi = reader.u32(pb) if pb else 0
            b = reader.buffers[bi]
            pd = reader.foff(b, 0)
            if pd:
                v = pd + reader.u32(pd)
                return reader.u32(v) > 0
            p_sz = reader.foff(b, 2)
            return (reader.u64(p_sz) > 0) if p_sz else False

        def get_const(ti: int) -> np.ndarray:
            if ti not in const_arrays:
                arr = reader.tensor_data(ti)
                if arr is None:
                    raise ValueError(f"Missing const data for tensor {ti}")
                const_arrays[ti] = arr
            return const_arrays[ti]

        def ensure_const_init(ti: int) -> str:
            name = f"c_{ti}"
            if name not in initializers:
                initializers[name] = numpy_helper.from_array(get_const(ti), name=name)
            return name

        in_ti = reader.inputs[0]
        tensor_names[in_ti] = "image"

        def get_in(ti: int) -> str:
            if ti < 0:
                return ""
            if ti in tensor_names:
                return tensor_names[ti]
            if is_const(ti):
                return ensure_const_init(ti)
            name = f"t_{ti}"
            tensor_names[ti] = name
            return name

        def set_out(ti: int) -> str:
            name = f"t_{ti}"
            tensor_names[ti] = name
            return name

        def emit_act(x_name: str, act: int, final_out: str) -> str:
            if act == ACT_NONE:
                return x_name
            if act == ACT_RELU:
                nodes.append(helper.make_node("Relu", [x_name], [final_out], name=next_name("Relu")))
                return final_out
            if act == ACT_RELU6:
                lo = add_const(next_name("c0"), np.array(0.0, dtype=np.float32))
                hi = add_const(next_name("c6"), np.array(6.0, dtype=np.float32))
                nodes.append(helper.make_node("Clip", [x_name, lo, hi], [final_out], name=next_name("Relu6")))
                return final_out
            if act == ACT_RELU_N1_TO_1:
                lo = add_const(next_name("cm1"), np.array(-1.0, dtype=np.float32))
                hi = add_const(next_name("c1"), np.array(1.0, dtype=np.float32))
                nodes.append(helper.make_node("Clip", [x_name, lo, hi], [final_out], name=next_name("ClipN1P1")))
                return final_out
            raise NotImplementedError(f"Unsupported fused activation {act}")

        def emit_binary(op_type: str, op) -> None:
            ins = reader.op_ins(op)
            out_ti = reader.op_outs(op)[0]
            opt_t = reader.op_opt_table(op)
            act = reader.buf[reader.foff(opt_t, 0)] if opt_t and reader.foff(opt_t, 0) else ACT_NONE
            a = get_in(ins[0])
            b = get_in(ins[1])
            final_out = set_out(out_ti)
            if act == ACT_NONE:
                nodes.append(helper.make_node(op_type, [a, b], [final_out], name=next_name(op_type)))
            else:
                tmp = next_name(f"{op_type}_pre")
                nodes.append(helper.make_node(op_type, [a, b], [tmp], name=next_name(op_type)))
                emit_act(tmp, act, final_out)

        n_ops = len(reader.ops)
        op_codes = [reader.op_code(op) for op in reader.ops]
        op_inputs = [reader.op_ins(op) for op in reader.ops]
        op_outputs = [reader.op_outs(op) for op in reader.ops]
        output_set = set(reader.outputs)
        consumers: dict[int, list[int]] = {}
        for i, ins in enumerate(op_inputs):
            for ti in ins:
                if ti >= 0:
                    consumers.setdefault(ti, []).append(i)

        # Fuse 13-op JAX->TFLite LayerNormalization pattern
        skip_ops: set[int] = set()
        ln_fusions: dict[int, tuple[int, int, int, int, int, float]] = {}
        i = 0
        while i + 12 < n_ops:
            if op_codes[i : i + 13] == [18, 40, 40, 18, 41, 22, 41, 0, 22, 76, 18, 18, 0]:
                x_ti = op_inputs[i][0]
                if op_inputs[i][1] != x_ti:
                    i += 1
                    continue
                x2_ti = op_outputs[i][0]
                if op_inputs[i + 1][0] != x_ti or op_inputs[i + 2][0] != x2_ti:
                    i += 1
                    continue
                axis_arr = get_const(op_inputs[i + 1][1]).reshape(-1)
                axis2_arr = get_const(op_inputs[i + 2][1]).reshape(-1)
                if len(axis_arr) != 1 or len(axis2_arr) != 1 or int(axis_arr[0]) != int(axis2_arr[0]):
                    i += 1
                    continue
                rank = len(reader.tensor_shape(x_ti))
                axis = int(axis_arr[0])
                if axis < 0:
                    axis += rank
                if axis != rank - 1:
                    i += 1
                    continue
                mean_ti, mean_x2_ti = op_outputs[i + 1][0], op_outputs[i + 2][0]
                mean2_ti, var_ti = op_outputs[i + 3][0], op_outputs[i + 4][0]
                mean_r_ti, dx_ti = op_outputs[i + 5][0], op_outputs[i + 6][0]
                var_eps_ti, var_eps_r_ti = op_outputs[i + 7][0], op_outputs[i + 8][0]
                inv_ti, scaled_ti = op_outputs[i + 9][0], op_outputs[i + 10][0]
                norm_g_ti, out_ti = op_outputs[i + 11][0], op_outputs[i + 12][0]

                if op_inputs[i + 3] != [mean_ti, mean_ti] or op_inputs[i + 4] != [mean_x2_ti, mean2_ti]:
                    i += 1
                    continue
                if op_inputs[i + 5][0] != mean_ti or op_inputs[i + 6] != [x_ti, mean_r_ti]:
                    i += 1
                    continue
                if var_ti not in op_inputs[i + 7]:
                    i += 1
                    continue
                eps_ti = op_inputs[i + 7][1] if op_inputs[i + 7][0] == var_ti else op_inputs[i + 7][0]
                if not is_const(eps_ti) or get_const(eps_ti).size != 1:
                    i += 1
                    continue
                if op_inputs[i + 8][0] != var_eps_ti or op_inputs[i + 9] != [var_eps_r_ti]:
                    i += 1
                    continue
                if inv_ti not in op_inputs[i + 10]:
                    i += 1
                    continue
                gamma_ti = op_inputs[i + 10][1] if op_inputs[i + 10][0] == inv_ti else op_inputs[i + 10][0]
                if not is_const(gamma_ti) or set(op_inputs[i + 11]) != {dx_ti, scaled_ti}:
                    i += 1
                    continue
                if norm_g_ti not in op_inputs[i + 12]:
                    i += 1
                    continue
                beta_ti = op_inputs[i + 12][1] if op_inputs[i + 12][0] == norm_g_ti else op_inputs[i + 12][0]
                if not is_const(beta_ti):
                    i += 1
                    continue

                intermediates = [
                    x2_ti, mean_ti, mean_x2_ti, mean2_ti, var_ti, mean_r_ti,
                    dx_ti, var_eps_ti, var_eps_r_ti, inv_ti, scaled_ti, norm_g_ti,
                ]
                if any((ti in output_set) or any(c < i or c > i + 12 for c in consumers.get(ti, [])) for ti in intermediates):
                    i += 1
                    continue

                ln_fusions[i] = (out_ti, x_ti, gamma_ti, beta_ti, axis, float(get_const(eps_ti).reshape(-1)[0]))
                skip_ops.update(range(i + 1, i + 13))
                i += 13
                continue
            i += 1

        print(f"Fusing {len(ln_fusions)} LayerNormalization blocks (out of {n_ops} TFLite ops)...")

        for op_idx, op in enumerate(reader.ops):
            if op_idx in skip_ops:
                continue
            if op_idx in ln_fusions:
                out_ti, x_ti, gamma_ti, beta_ti, axis, eps = ln_fusions[op_idx]
                g_name = add_const(f"ln_g_{op_idx}_{gamma_ti}", get_const(gamma_ti).reshape(-1).astype(np.float32))
                b_name = add_const(f"ln_b_{op_idx}_{beta_ti}", get_const(beta_ti).reshape(-1).astype(np.float32))
                nodes.append(
                    helper.make_node(
                        "LayerNormalization",
                        [get_in(x_ti), g_name, b_name],
                        [set_out(out_ti)],
                        name=next_name("LayerNorm"),
                        axis=axis,
                        epsilon=eps,
                    )
                )
                continue

            code = op_codes[op_idx]
            ins = op_inputs[op_idx]
            outs = op_outputs[op_idx]
            opt_t = reader.op_opt_table(op)

            if code == 0:
                emit_binary("Add", op)
            elif code == 18:
                emit_binary("Mul", op)
            elif code == 41:
                emit_binary("Sub", op)
            elif code == 42:
                emit_binary("Div", op)
            elif code == 57:  # MINIMUM
                nodes.append(helper.make_node("Min", [get_in(ins[0]), get_in(ins[1])], [set_out(outs[0])], name=next_name("Min")))
            elif code == 63:  # LESS_EQUAL
                nodes.append(helper.make_node("LessOrEqual", [get_in(ins[0]), get_in(ins[1])], [set_out(outs[0])], name=next_name("LessOrEqual")))
            elif code == 64:  # SELECT
                nodes.append(helper.make_node("Where", [get_in(ins[0]), get_in(ins[1]), get_in(ins[2])], [set_out(outs[0])], name=next_name("Where")))
            elif code == 47:  # EXP
                nodes.append(helper.make_node("Exp", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Exp")))
            elif code == 101:  # ABS
                nodes.append(helper.make_node("Abs", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Abs")))
            elif code == 158:  # SIGN
                nodes.append(helper.make_node("Sign", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Sign")))
            elif code == 76:  # RSQRT
                sq = next_name("sqrt")
                nodes.append(helper.make_node("Sqrt", [get_in(ins[0])], [sq], name=next_name("Sqrt")))
                one = add_const(next_name("one_f32"), np.array(1.0, dtype=np.float32))
                nodes.append(helper.make_node("Div", [one, sq], [set_out(outs[0])], name=next_name("Rsqrt")))
            elif code == 53:  # CAST
                dst_tfl = reader.tensor_type(outs[0])
                onnx_dt = {
                    TFL_FLOAT32: TensorProto.FLOAT,
                    TFL_FLOAT16: TensorProto.FLOAT16,
                    TFL_INT32: TensorProto.INT32,
                    TFL_INT64: TensorProto.INT64,
                    TFL_UINT8: TensorProto.UINT8,
                    TFL_BOOL: TensorProto.BOOL,
                }[dst_tfl]
                nodes.append(helper.make_node("Cast", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Cast"), to=onnx_dt))
            elif code == 3:  # CONV_2D
                padding = reader.buf[reader.foff(opt_t, 0)] if opt_t and reader.foff(opt_t, 0) else 0
                sw = reader.i32(reader.foff(opt_t, 1)) if opt_t and reader.foff(opt_t, 1) else 1
                sh = reader.i32(reader.foff(opt_t, 2)) if opt_t and reader.foff(opt_t, 2) else 1
                act = reader.buf[reader.foff(opt_t, 3)] if opt_t and reader.foff(opt_t, 3) else ACT_NONE
                dw = reader.i32(reader.foff(opt_t, 4)) if opt_t and reader.foff(opt_t, 4) else 1
                dh = reader.i32(reader.foff(opt_t, 5)) if opt_t and reader.foff(opt_t, 5) else 1
                x_nchw = next_name("conv_in_nchw")
                nodes.append(helper.make_node("Transpose", [get_in(ins[0])], [x_nchw], name=next_name("NHWC2NCHW"), perm=[0, 3, 1, 2]))
                w_ohwi = get_const(ins[1])
                w_name = add_const(f"conv_w_{ins[1]}", np.transpose(w_ohwi, (0, 3, 1, 2)).copy())
                conv_ins = [x_nchw, w_name]
                if len(ins) > 2 and ins[2] >= 0:
                    conv_ins.append(ensure_const_init(ins[2]))
                in_shape = reader.tensor_shape(ins[0])
                pads = calc_same_pads(in_shape[1], in_shape[2], w_ohwi.shape[1], w_ohwi.shape[2], sh, sw) if padding == 0 else [0, 0, 0, 0]
                conv_out = next_name("conv_out_nchw")
                nodes.append(
                    helper.make_node(
                        "Conv", conv_ins, [conv_out], name=next_name("Conv"),
                        strides=[sh, sw], dilations=[max(1, dh), max(1, dw)], pads=pads,
                    )
                )
                act_out = next_name("conv_act") if act != ACT_NONE else conv_out
                if act != ACT_NONE:
                    emit_act(conv_out, act, act_out)
                nodes.append(helper.make_node("Transpose", [act_out], [set_out(outs[0])], name=next_name("NCHW2NHWC"), perm=[0, 2, 3, 1]))
            elif code == 9:  # FULLY_CONNECTED
                act = reader.buf[reader.foff(opt_t, 0)] if opt_t and reader.foff(opt_t, 0) else ACT_NONE
                w_nk = get_const(ins[1])
                w_name = add_const(f"fc_w_{ins[1]}", w_nk.T.copy())
                mm_out = next_name("fc_mm")
                nodes.append(helper.make_node("MatMul", [get_in(ins[0]), w_name], [mm_out], name=next_name("MatMul")))
                final_out = set_out(outs[0])
                if len(ins) > 2 and ins[2] >= 0:
                    b_name = ensure_const_init(ins[2])
                    if act == ACT_NONE:
                        nodes.append(helper.make_node("Add", [mm_out, b_name], [final_out], name=next_name("AddBias")))
                    else:
                        tmp = next_name("fc_add")
                        nodes.append(helper.make_node("Add", [mm_out, b_name], [tmp], name=next_name("AddBias")))
                        emit_act(tmp, act, final_out)
                else:
                    if act == ACT_NONE:
                        tensor_names[outs[0]] = mm_out
                    else:
                        emit_act(mm_out, act, final_out)
            elif code == 22:  # RESHAPE
                shape = get_const(ins[1]).astype(np.int64) if (len(ins) > 1 and ins[1] >= 0 and is_const(ins[1])) else np.array(reader.tensor_shape(outs[0]), dtype=np.int64)
                s_name = add_const(next_name("shape"), shape)
                nodes.append(helper.make_node("Reshape", [get_in(ins[0]), s_name], [set_out(outs[0])], name=next_name("Reshape")))
            elif code == 39:  # TRANSPOSE
                perm = [int(p) for p in get_const(ins[1]).tolist()]
                nodes.append(helper.make_node("Transpose", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Transpose"), perm=perm))
            elif code == 25:  # SOFTMAX
                nodes.append(helper.make_node("Softmax", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Softmax"), axis=-1))
            elif code == 126:  # BATCH_MATMUL
                adj_x = bool(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else False
                adj_y = bool(reader.buf[reader.foff(opt_t, 1)]) if opt_t and reader.foff(opt_t, 1) else False
                a, b = get_in(ins[0]), get_in(ins[1])
                if adj_x:
                    rank = len(reader.tensor_shape(ins[0]))
                    a_t = next_name("bmm_at")
                    nodes.append(helper.make_node("Transpose", [a], [a_t], name=next_name("Transpose"), perm=list(range(rank - 2)) + [rank - 1, rank - 2]))
                    a = a_t
                if adj_y:
                    rank = len(reader.tensor_shape(ins[1]))
                    b_t = next_name("bmm_bt")
                    nodes.append(helper.make_node("Transpose", [b], [b_t], name=next_name("Transpose"), perm=list(range(rank - 2)) + [rank - 1, rank - 2]))
                    b = b_t
                nodes.append(helper.make_node("MatMul", [a, b], [set_out(outs[0])], name=next_name("BMM")))
            elif code == 150:  # GELU
                approx = bool(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else False
                nodes.append(helper.make_node("Gelu", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Gelu"), approximate="tanh" if approx else "none"))
            elif code == 2:  # CONCATENATION
                axis = reader.i32(reader.foff(opt_t, 0)) if opt_t and reader.foff(opt_t, 0) else 0
                nodes.append(helper.make_node("Concat", [get_in(ti) for ti in ins], [set_out(outs[0])], name=next_name("Concat"), axis=axis))
            elif code == 40:  # MEAN
                keep_dims = int(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else 0
                axes_name = add_const(next_name("mean_axes"), get_const(ins[1]).astype(np.int64).reshape(-1))
                nodes.append(helper.make_node("ReduceMean", [get_in(ins[0]), axes_name], [set_out(outs[0])], name=next_name("ReduceMean"), keepdims=keep_dims))
            else:
                raise NotImplementedError(f"Unsupported opcode {code} at op_idx={op_idx}")

        # Exact serving outputs: landmarks_pixel [1, 729, 2], landmarks_variances [1, 729, 1]
        out_map = {2568: "landmarks_pixel", 2570: "landmarks_variances"}
        graph_outputs = []
        for out_ti, out_name in out_map.items():
            nodes.append(helper.make_node("Identity", [tensor_names[out_ti]], [out_name], name=next_name("Out")))
            graph_outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, reader.tensor_shape(out_ti)))

        graph_inputs = [helper.make_tensor_value_info("image", TensorProto.UINT8, reader.tensor_shape(in_ti))]
        graph = helper.make_graph(nodes, "glr_head_large_v4", graph_inputs, graph_outputs, initializer=list(initializers.values()))
        model = helper.make_model(graph, producer_name="gnm-native-converter", opset_imports=[helper.make_opsetid("", 20)])
        model.ir_version = 10
        stats = {"total_tflite_ops": n_ops, "fused_layernorm": len(ln_fusions), "onnx_nodes": len(nodes), "onnx_initializers": len(initializers)}
        return model, stats
    finally:
        reader.close()


def convert_glr_fp32_to_fp16(fp32_onnx: Path, fp16_onnx: Path) -> None:
    """Keep the final 2 FC head MatMuls + unwarp/exp decode head in FP32; cast backbone to FP16."""
    print(f"Converting backbone to FP16: {fp32_onnx.name} -> {fp16_onnx.name} ...")
    model = onnx.load(str(fp32_onnx), load_external_data=True)
    inits = {t.name: t for t in model.graph.initializer}
    consumers: dict[str, list[int]] = {}
    producers: dict[str, int] = {}
    for i, n in enumerate(model.graph.node):
        for o in n.output:
            if o:
                producers[o] = i
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(i)

    fc_indices = [i for i, n in enumerate(model.graph.node) if n.op_type == "MatMul" and n.input[1] in inits]
    head_fc = fc_indices[-2:]  # [1024->2] coords, [1024->1] log_var
    head_nodes = set(head_fc)
    queue = list(head_fc)
    while queue:
        idx = queue.pop()
        for o in model.graph.node[idx].output:
            for c in consumers.get(o, []):
                if c not in head_nodes:
                    head_nodes.add(c)
                    queue.append(c)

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

    print(f"  Keeping {len(head_nodes)} head nodes in FP32 (entries: {entry_tensors})")

    init_consumers: dict[str, list[int]] = {}
    for i, n in enumerate(model.graph.node):
        for inp in n.input:
            if inp in inits:
                init_consumers.setdefault(inp, []).append(i)

    new_inits = []
    cast_cnt = 0
    for t in model.graph.initializer:
        cs = init_consumers.get(t.name, [])
        head_only = cs and all(c in head_nodes for c in cs)
        if t.data_type == TensorProto.FLOAT and not head_only:
            arr = numpy_helper.to_array(t)
            arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr16, name=t.name))
            cast_cnt += 1
        else:
            new_inits.append(t)

    bridge_map = {et: f"{et}_to_fp32" for et in entry_tensors}
    bridge_done: set[str] = set()
    new_nodes = []
    for i, n in enumerate(model.graph.node):
        if i in head_nodes:
            cloned = helper.make_node(n.op_type, [bridge_map.get(x, x) for x in n.input], list(n.output), name=n.name, domain=n.domain)
            cloned.attribute.extend(n.attribute)
            new_nodes.append(cloned)
            continue
        if n.op_type == "Cast":
            to_attr = next((a for a in n.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT:
                new_nodes.append(helper.make_node("Cast", list(n.input), list(n.output), name=n.name, to=TensorProto.FLOAT16))
            else:
                new_nodes.append(n)
        else:
            new_nodes.append(n)
        for o in n.output:
            if o in bridge_map and o not in bridge_done:
                new_nodes.append(helper.make_node("Cast", [o], [bridge_map[o]], name=f"BridgeFP32_{o}", to=TensorProto.FLOAT))
                bridge_done.add(o)

    g = helper.make_graph(new_nodes, model.graph.name, list(model.graph.input), list(model.graph.output), initializer=new_inits)
    m16 = helper.make_model(g, producer_name=model.producer_name, opset_imports=list(model.opset_import))
    m16.ir_version = model.ir_version
    print(f"  Cast {cast_cnt} FLOAT32 initializers -> FLOAT16")
    save_onnx_external(m16, fp16_onnx)
    del model, m16
    onnx.checker.check_model(str(fp16_onnx))
    print("  ONNX FP16 checker PASSED!")


def load_crop_448(img_path: Path) -> np.ndarray:
    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize((448, 448), Image.BILINEAR)
    return np.asarray(crop, dtype=np.uint8)[None, ...]


def verify_fp32_vs_litert(tflite_path: Path, onnx_fp32: Path, ref_path: Path) -> None:
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter

    print("\nVerifying FP32 ONNX vs ai_edge_litert...")
    interp = Interpreter(model_path=str(tflite_path))
    runner = interp.get_signature_runner("serving_default")
    sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])

    dump: dict[str, np.ndarray] = {}
    for p in [Path("public/samples/image_01.jpg"), Path("public/samples/image_03.jpg")]:
        if not p.exists():
            continue
        arr = load_crop_448(p)
        dump[f"{p.stem}__input_u8"] = arr

        t0 = time.perf_counter()
        ref = runner(image=arr)
        t_tfl = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        got_c, got_v = sess.run(["landmarks_pixel", "landmarks_variances"], {"image": arr})
        t_ox = (time.perf_counter() - t0) * 1000.0

        rc = ref["landmarks_pixel"].astype(np.float32)
        rv = ref["landmarks_variances"].astype(np.float32)
        dump[f"{p.stem}__landmarks_pixel"] = rc
        dump[f"{p.stem}__landmarks_variances"] = rv

        print(f"  {p.name} (TFLite CPU: {t_tfl:.0f} ms | ORT CPU: {t_ox:.0f} ms):")
        print(f"    coords max_err={np.max(np.abs(got_c - rc)):.3e} px | mean_err={np.mean(np.abs(got_c - rc)):.3e} px")
        print(f"    vars   max_err={np.max(np.abs(got_v - rv)):.3e} | mean_err={np.mean(np.abs(got_v - rv)):.3e}")

    np.savez(ref_path, **dump)
    print(f"  Saved reference outputs -> {ref_path}")


def build_trt_fp16_engine(fp16_onnx: Path, engine_path: Path, workspace_mb: int = 1024) -> None:
    import tensorrt as trt

    print(f"\nBuilding TensorRT 11.5 FP16 engine: {fp16_onnx.name} -> {engine_path.name} (workspace={workspace_mb} MiB)...")
    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(fp16_onnx)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TRT ONNX parse failed:\n" + "\n".join(errs))

    print(f"  Parsed {network.num_layers} layers | inputs={network.num_inputs} outputs={network.num_outputs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build glr_head_large_fp16.engine")
    engine_path.write_bytes(serialized)
    print(f"  Built {engine_path.name} in {time.perf_counter() - t0:.1f}s ({engine_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--workspace-mb", type=int, default=1024)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    cd: Path = args.cache_dir
    tflite_path = cd / "model.tflite"
    fp32_onnx = cd / "glr_head_large_fp32.onnx"
    fp16_onnx = cd / "glr_head_large_fp16.onnx"
    engine_path = cd / "glr_head_large_fp16.engine"
    ref_path = cd / "tflite_ref.npz"

    if not fp32_onnx.exists():
        print(f"Converting {tflite_path} -> {fp32_onnx} ...")
        m32, stats = convert_glr_to_onnx(tflite_path)
        print(f"Conversion stats: {stats}")
        save_onnx_external(m32, fp32_onnx)
        del m32
        onnx.checker.check_model(str(fp32_onnx))
        print("ONNX FP32 checker PASSED!")

    if not args.skip_verify and not ref_path.exists():
        verify_fp32_vs_litert(tflite_path, fp32_onnx, ref_path)

    if not fp16_onnx.exists():
        convert_glr_fp32_to_fp16(fp32_onnx, fp16_onnx)

    build_trt_fp16_engine(fp16_onnx, engine_path, workspace_mb=args.workspace_mb)


if __name__ == "__main__":
    main()
