#!/usr/bin/env python3
"""
Convert Google's `gmr_head/model.tflite` (v4.0, Subgraph 0 'inference') to clean
FP32 ONNX with external data, fuse LayerNormalization blocks & opset-20 Gelu,
validate with onnx.checker, and verify outputs against ai_edge_litert.
"""

from __future__ import annotations

import argparse
import math
import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# TFLite TensorType enum
TFL_FLOAT32 = 0
TFL_FLOAT16 = 1
TFL_INT32 = 2
TFL_UINT8 = 3
TFL_INT64 = 4
TFL_BOOL = 6

TFL_TO_NP = {
    TFL_FLOAT32: np.float32,
    TFL_FLOAT16: np.float16,
    TFL_INT32: np.int32,
    TFL_UINT8: np.uint8,
    TFL_INT64: np.int64,
    TFL_BOOL: np.bool_,
}

# TFLite ActivationFunctionType enum
ACT_NONE = 0
ACT_RELU = 1
ACT_RELU_N1_TO_1 = 2
ACT_RELU6 = 3


class TfliteMmapReader:
    def __init__(self, path: Path):
        self.f = path.open("rb")
        self.buf = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.root = self.u32(0)
        self.opcodes = self.tvec(self.root, 1)
        self.subgraphs = self.tvec(self.root, 2)
        self.buffers = self.tvec(self.root, 4)
        self.sg = self.subgraphs[0]
        self.tensors = self.tvec(self.sg, 0)
        self.inputs = self.ivec(self.sg, 1)
        self.outputs = self.ivec(self.sg, 2)
        self.ops = self.tvec(self.sg, 3)

    def close(self) -> None:
        self.buf.close()
        self.f.close()

    def u16(self, o: int) -> int:
        return struct.unpack_from("<H", self.buf, o)[0]

    def i32(self, o: int) -> int:
        return struct.unpack_from("<i", self.buf, o)[0]

    def u32(self, o: int) -> int:
        return struct.unpack_from("<I", self.buf, o)[0]

    def u64(self, o: int) -> int:
        return struct.unpack_from("<Q", self.buf, o)[0]

    def f32(self, o: int) -> float:
        return struct.unpack_from("<f", self.buf, o)[0]

    def foff(self, t: int, idx: int) -> int:
        vt = t - self.i32(t)
        vl = self.u16(vt)
        f = 4 + idx * 2
        if f >= vl:
            return 0
        r = self.u16(vt + f)
        return t + r if r else 0

    def tvec(self, t: int, idx: int) -> list[int]:
        p = self.foff(t, idx)
        if not p:
            return []
        v = p + self.u32(p)
        n = self.u32(v)
        return [v + 4 + i * 4 + self.u32(v + 4 + i * 4) for i in range(n)]

    def ivec(self, t: int, idx: int) -> list[int]:
        p = self.foff(t, idx)
        if not p:
            return []
        v = p + self.u32(p)
        n = self.u32(v)
        return [self.i32(v + 4 + i * 4) for i in range(n)]

    def tensor_shape(self, ti: int) -> list[int]:
        return self.ivec(self.tensors[ti], 0)

    def tensor_type(self, ti: int) -> int:
        p = self.foff(self.tensors[ti], 1)
        return self.buf[p] if p else 0

    def tensor_data(self, ti: int) -> np.ndarray | None:
        t = self.tensors[ti]
        pb = self.foff(t, 2)
        bi = self.u32(pb) if pb else 0
        b = self.buffers[bi]
        pd = self.foff(b, 0)
        if pd:
            v = pd + self.u32(pd)
            n = self.u32(v)
            if n == 0:
                return None
            raw = memoryview(self.buf)[v + 4 : v + 4 + n]
        else:
            p_off = self.foff(b, 1)
            p_sz = self.foff(b, 2)
            sz = self.u64(p_sz) if p_sz else 0
            if sz == 0:
                return None
            off = self.u64(p_off) if p_off else 0
            raw = memoryview(self.buf)[off : off + sz]
        tp = self.tensor_type(ti)
        shape = self.tensor_shape(ti)
        dtype = TFL_TO_NP[tp]
        arr = np.frombuffer(raw, dtype=dtype).copy()
        return arr.reshape(shape) if shape else arr.reshape(())

    def op_code(self, op: int) -> int:
        p = self.foff(op, 0)
        oc = self.opcodes[self.u32(p) if p else 0]
        pb = self.foff(oc, 3)
        pd = self.foff(oc, 0)
        return self.i32(pb) if pb else (self.buf[pd] if pd else 0)

    def op_opt_table(self, op: int) -> int:
        po = self.foff(op, 4)
        return (po + self.u32(po)) if po else 0

    def op_ins(self, op: int) -> list[int]:
        return self.ivec(op, 1)

    def op_outs(self, op: int) -> list[int]:
        return self.ivec(op, 2)


def calc_same_pads(in_h: int, in_w: int, kh: int, kw: int, sh: int, sw: int) -> list[int]:
    out_h = math.ceil(in_h / sh)
    out_w = math.ceil(in_w / sw)
    pad_h = max((out_h - 1) * sh + kh - in_h, 0)
    pad_w = max((out_w - 1) * sw + kw - in_w, 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return [pad_top, pad_left, pad_bottom, pad_right]


def default_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache" / "gmr_head"
    return Path.home() / ".cache" / "gnm-native-cache" / "gmr_head"


def convert_gmr_to_onnx(tflite_path: Path) -> tuple[onnx.ModelProto, dict[str, int]]:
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

        # Identify which tensors are constants (have buffer data)
        # Load lazily on first use to minimize peak RAM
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
                    raise ValueError(f"Tensor {ti} expected to be constant but has no data")
                const_arrays[ti] = arr
            return const_arrays[ti]

        def ensure_const_init(ti: int) -> str:
            name = f"c_{ti}"
            if name not in initializers:
                arr = get_const(ti)
                initializers[name] = numpy_helper.from_array(arr, name=name)
            return name

        # Input/output tensor names matching signature 'inference'
        in_ti = reader.inputs[0]
        tensor_names[in_ti] = "color_image"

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

        def set_out(ti: int, name: str | None = None) -> str:
            out_name = name or f"t_{ti}"
            tensor_names[ti] = out_name
            return out_name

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

        def emit_binary(op_type: str, op_idx: int, op: int) -> None:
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

        # Build consumer counts so we can safely fuse LayerNorm blocks without dropping shared tensors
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

        # Detect standard 13-op JAX->TFLite LayerNormalization pattern:
        #   i+0:  MUL(x, x)           -> x2
        #   i+1:  MEAN(x, axis)       -> mean
        #   i+2:  MEAN(x2, axis)      -> mean_x2
        #   i+3:  MUL(mean, mean)     -> mean2
        #   i+4:  SUB(mean_x2, mean2) -> var   (usually act=RELU)
        #   i+5:  RESHAPE(mean, s)    -> mean_r
        #   i+6:  SUB(x, mean_r)      -> dx
        #   i+7:  ADD(var, eps)       -> var_eps
        #   i+8:  RESHAPE(var_eps, s) -> var_eps_r
        #   i+9:  RSQRT(var_eps_r)    -> inv
        #   i+10: MUL(inv, gamma)     -> scaled
        #   i+11: MUL(dx, scaled)     -> norm_g
        #   i+12: ADD(norm_g, beta)   -> out
        skip_ops: set[int] = set()
        ln_fusions: dict[int, tuple[int, int, int, int, int, float]] = {}  # start -> (end_out_ti, x_ti, gamma_ti, beta_ti, axis, eps)
        i = 0
        while i + 12 < n_ops:
            if (
                op_codes[i : i + 13]
                == [18, 40, 40, 18, 41, 22, 41, 0, 22, 76, 18, 18, 0]
            ):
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
                mean_ti = op_outputs[i + 1][0]
                mean_x2_ti = op_outputs[i + 2][0]
                mean2_ti = op_outputs[i + 3][0]
                var_ti = op_outputs[i + 4][0]
                mean_r_ti = op_outputs[i + 5][0]
                dx_ti = op_outputs[i + 6][0]
                var_eps_ti = op_outputs[i + 7][0]
                var_eps_r_ti = op_outputs[i + 8][0]
                inv_ti = op_outputs[i + 9][0]
                scaled_ti = op_outputs[i + 10][0]
                norm_g_ti = op_outputs[i + 11][0]
                out_ti = op_outputs[i + 12][0]

                # Verify wiring
                if op_inputs[i + 3] != [mean_ti, mean_ti]:
                    i += 1
                    continue
                if op_inputs[i + 4] != [mean_x2_ti, mean2_ti]:
                    i += 1
                    continue
                if op_inputs[i + 5][0] != mean_ti:
                    i += 1
                    continue
                if op_inputs[i + 6] != [x_ti, mean_r_ti]:
                    i += 1
                    continue
                # ADD(var, eps)
                if var_ti not in op_inputs[i + 7]:
                    i += 1
                    continue
                eps_ti = op_inputs[i + 7][1] if op_inputs[i + 7][0] == var_ti else op_inputs[i + 7][0]
                if not is_const(eps_ti):
                    i += 1
                    continue
                eps_arr = get_const(eps_ti)
                if eps_arr.size != 1:
                    i += 1
                    continue
                if op_inputs[i + 8][0] != var_eps_ti or op_inputs[i + 9] != [var_eps_r_ti]:
                    i += 1
                    continue
                if inv_ti not in op_inputs[i + 10]:
                    i += 1
                    continue
                gamma_ti = op_inputs[i + 10][1] if op_inputs[i + 10][0] == inv_ti else op_inputs[i + 10][0]
                if not is_const(gamma_ti):
                    i += 1
                    continue
                if set(op_inputs[i + 11]) != {dx_ti, scaled_ti}:
                    i += 1
                    continue
                if norm_g_ti not in op_inputs[i + 12]:
                    i += 1
                    continue
                beta_ti = op_inputs[i + 12][1] if op_inputs[i + 12][0] == norm_g_ti else op_inputs[i + 12][0]
                if not is_const(beta_ti):
                    i += 1
                    continue

                # Ensure no intermediate tensor escapes outside [i, i+12]
                intermediates = [
                    x2_ti, mean_ti, mean_x2_ti, mean2_ti, var_ti, mean_r_ti,
                    dx_ti, var_eps_ti, var_eps_r_ti, inv_ti, scaled_ti, norm_g_ti,
                ]
                escapes = any(
                    (ti in output_set) or any(c < i or c > i + 12 for c in consumers.get(ti, []))
                    for ti in intermediates
                )
                if escapes:
                    i += 1
                    continue

                ln_fusions[i] = (out_ti, x_ti, gamma_ti, beta_ti, axis, float(eps_arr.reshape(-1)[0]))
                for j in range(i + 1, i + 13):
                    skip_ops.add(j)
                i += 13
                continue
            i += 1

        stats = {
            "total_tflite_ops": n_ops,
            "fused_layernorm": len(ln_fusions),
            "fc_ops": 0,
            "conv_ops": 0,
            "bmm_ops": 0,
            "gelu_ops": 0,
        }
        print(f"Fusing {len(ln_fusions)} LayerNormalization blocks (out of {n_ops} TFLite ops)...")

        # Emit ONNX nodes
        for op_idx, op in enumerate(reader.ops):
            if op_idx in skip_ops:
                continue

            if op_idx in ln_fusions:
                out_ti, x_ti, gamma_ti, beta_ti, axis, eps = ln_fusions[op_idx]
                x = get_in(x_ti)
                # LayerNormalization expects 1D gamma/beta matching normalized dim
                gamma = get_const(gamma_ti).reshape(-1).astype(np.float32)
                beta = get_const(beta_ti).reshape(-1).astype(np.float32)
                g_name = add_const(f"ln_g_{op_idx}_{gamma_ti}", gamma)
                b_name = add_const(f"ln_b_{op_idx}_{beta_ti}", beta)
                out_name = set_out(out_ti)
                nodes.append(
                    helper.make_node(
                        "LayerNormalization",
                        [x, g_name, b_name],
                        [out_name],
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

            if code == 0:  # ADD
                emit_binary("Add", op_idx, op)
            elif code == 18:  # MUL
                emit_binary("Mul", op_idx, op)
            elif code == 41:  # SUB
                emit_binary("Sub", op_idx, op)
            elif code == 42:  # DIV
                emit_binary("Div", op_idx, op)
            elif code == 55:  # MAXIMUM
                nodes.append(
                    helper.make_node("Max", [get_in(ins[0]), get_in(ins[1])], [set_out(outs[0])], name=next_name("Max"))
                )
            elif code == 19:  # RELU
                nodes.append(helper.make_node("Relu", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Relu")))
            elif code == 47:  # EXP
                nodes.append(helper.make_node("Exp", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Exp")))
            elif code == 59:  # NEG
                nodes.append(helper.make_node("Neg", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Neg")))
            elif code == 73:  # LOG
                nodes.append(helper.make_node("Log", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Log")))
            elif code == 101:  # ABS
                nodes.append(helper.make_node("Abs", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Abs")))
            elif code == 92:  # SQUARE
                x = get_in(ins[0])
                nodes.append(helper.make_node("Mul", [x, x], [set_out(outs[0])], name=next_name("Square")))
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
                nodes.append(
                    helper.make_node("Cast", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Cast"), to=onnx_dt)
                )
            elif code == 3:  # CONV_2D
                stats["conv_ops"] += 1
                padding = reader.buf[reader.foff(opt_t, 0)] if opt_t and reader.foff(opt_t, 0) else 0
                sw = reader.i32(reader.foff(opt_t, 1)) if opt_t and reader.foff(opt_t, 1) else 1
                sh = reader.i32(reader.foff(opt_t, 2)) if opt_t and reader.foff(opt_t, 2) else 1
                act = reader.buf[reader.foff(opt_t, 3)] if opt_t and reader.foff(opt_t, 3) else ACT_NONE
                dw = reader.i32(reader.foff(opt_t, 4)) if opt_t and reader.foff(opt_t, 4) else 1
                dh = reader.i32(reader.foff(opt_t, 5)) if opt_t and reader.foff(opt_t, 5) else 1
                if dw <= 0:
                    dw = 1
                if dh <= 0:
                    dh = 1

                # NHWC -> NCHW
                x_nchw = next_name("conv_in_nchw")
                nodes.append(helper.make_node("Transpose", [get_in(ins[0])], [x_nchw], name=next_name("NHWC2NCHW"), perm=[0, 3, 1, 2]))

                w_ohwi = get_const(ins[1])
                w_oihw = np.transpose(w_ohwi, (0, 3, 1, 2)).copy()
                w_name = add_const(f"conv_w_{ins[1]}", w_oihw)

                conv_ins = [x_nchw, w_name]
                if len(ins) > 2 and ins[2] >= 0:
                    conv_ins.append(ensure_const_init(ins[2]))

                in_shape = reader.tensor_shape(ins[0])
                kh, kw = w_ohwi.shape[1], w_ohwi.shape[2]
                if padding == 0:  # SAME
                    pads = calc_same_pads(in_shape[1], in_shape[2], kh, kw, sh, sw)
                else:  # VALID
                    pads = [0, 0, 0, 0]

                conv_out = next_name("conv_out_nchw")
                nodes.append(
                    helper.make_node(
                        "Conv",
                        conv_ins,
                        [conv_out],
                        name=next_name("Conv"),
                        strides=[sh, sw],
                        dilations=[dh, dw],
                        pads=pads,
                    )
                )
                act_out = next_name("conv_act") if act != ACT_NONE else conv_out
                if act != ACT_NONE:
                    emit_act(conv_out, act, act_out)
                nodes.append(helper.make_node("Transpose", [act_out], [set_out(outs[0])], name=next_name("NCHW2NHWC"), perm=[0, 2, 3, 1]))
            elif code == 9:  # FULLY_CONNECTED
                stats["fc_ops"] += 1
                act = reader.buf[reader.foff(opt_t, 0)] if opt_t and reader.foff(opt_t, 0) else ACT_NONE
                keep_num_dims = reader.buf[reader.foff(opt_t, 2)] if opt_t and reader.foff(opt_t, 2) else 0
                x = get_in(ins[0])
                x_shape = reader.tensor_shape(ins[0])
                w_nk = get_const(ins[1])  # [N, K]
                n_out, k_in = w_nk.shape
                w_kn = w_nk.T.copy()
                w_name = add_const(f"fc_w_{ins[1]}", w_kn)

                if not keep_num_dims and len(x_shape) != 2:
                    s_name = add_const(next_name("fc_flat_shape"), np.array([-1, k_in], dtype=np.int64))
                    x_flat = next_name("fc_x_flat")
                    nodes.append(helper.make_node("Reshape", [x, s_name], [x_flat], name=next_name("Reshape")))
                    x_mm = x_flat
                else:
                    x_mm = x

                mm_out = next_name("fc_mm")
                nodes.append(helper.make_node("MatMul", [x_mm, w_name], [mm_out], name=next_name("MatMul")))

                has_bias = len(ins) > 2 and ins[2] >= 0
                final_out = set_out(outs[0])
                if has_bias:
                    b_name = ensure_const_init(ins[2])
                    if act == ACT_NONE:
                        nodes.append(helper.make_node("Add", [mm_out, b_name], [final_out], name=next_name("AddBias")))
                    else:
                        add_out = next_name("fc_add")
                        nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out], name=next_name("AddBias")))
                        emit_act(add_out, act, final_out)
                else:
                    if act == ACT_NONE:
                        tensor_names[outs[0]] = mm_out
                    else:
                        emit_act(mm_out, act, final_out)
            elif code == 22:  # RESHAPE
                x = get_in(ins[0])
                if len(ins) > 1 and ins[1] >= 0 and is_const(ins[1]):
                    shape = get_const(ins[1]).astype(np.int64)
                else:
                    shape = np.array(reader.tensor_shape(outs[0]), dtype=np.int64)
                s_name = add_const(next_name("shape"), shape)
                nodes.append(helper.make_node("Reshape", [x, s_name], [set_out(outs[0])], name=next_name("Reshape")))
            elif code == 39:  # TRANSPOSE
                perm = [int(p) for p in get_const(ins[1]).tolist()]
                nodes.append(helper.make_node("Transpose", [get_in(ins[0])], [set_out(outs[0])], name=next_name("Transpose"), perm=perm))
            elif code == 25:  # SOFTMAX
                beta = reader.f32(reader.foff(opt_t, 0)) if opt_t and reader.foff(opt_t, 0) else 1.0
                x = get_in(ins[0])
                if abs(beta - 1.0) > 1e-6:
                    b_c = add_const(next_name("beta"), np.array(beta, dtype=np.float32))
                    x_s = next_name("sm_scaled")
                    nodes.append(helper.make_node("Mul", [x, b_c], [x_s], name=next_name("Mul")))
                    x = x_s
                nodes.append(helper.make_node("Softmax", [x], [set_out(outs[0])], name=next_name("Softmax"), axis=-1))
            elif code == 126:  # BATCH_MATMUL
                stats["bmm_ops"] += 1
                adj_x = bool(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else False
                adj_y = bool(reader.buf[reader.foff(opt_t, 1)]) if opt_t and reader.foff(opt_t, 1) else False
                a = get_in(ins[0])
                b = get_in(ins[1])
                if adj_x:
                    rank = len(reader.tensor_shape(ins[0]))
                    perm = list(range(rank - 2)) + [rank - 1, rank - 2]
                    a_t = next_name("bmm_at")
                    nodes.append(helper.make_node("Transpose", [a], [a_t], name=next_name("Transpose"), perm=perm))
                    a = a_t
                if adj_y:
                    rank = len(reader.tensor_shape(ins[1]))
                    perm = list(range(rank - 2)) + [rank - 1, rank - 2]
                    b_t = next_name("bmm_bt")
                    nodes.append(helper.make_node("Transpose", [b], [b_t], name=next_name("Transpose"), perm=perm))
                    b = b_t
                nodes.append(helper.make_node("MatMul", [a, b], [set_out(outs[0])], name=next_name("BMM")))
            elif code == 150:  # GELU
                stats["gelu_ops"] += 1
                approx = bool(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else False
                nodes.append(
                    helper.make_node(
                        "Gelu",
                        [get_in(ins[0])],
                        [set_out(outs[0])],
                        name=next_name("Gelu"),
                        approximate="tanh" if approx else "none",
                    )
                )
            elif code == 2:  # CONCATENATION
                axis = reader.i32(reader.foff(opt_t, 0)) if opt_t and reader.foff(opt_t, 0) else 0
                act = reader.buf[reader.foff(opt_t, 1)] if opt_t and reader.foff(opt_t, 1) else ACT_NONE
                c_ins = [get_in(ti) for ti in ins]
                final_out = set_out(outs[0])
                if act == ACT_NONE:
                    nodes.append(helper.make_node("Concat", c_ins, [final_out], name=next_name("Concat"), axis=axis))
                else:
                    tmp = next_name("concat_pre")
                    nodes.append(helper.make_node("Concat", c_ins, [tmp], name=next_name("Concat"), axis=axis))
                    emit_act(tmp, act, final_out)
            elif code == 40:  # MEAN
                keep_dims = int(reader.buf[reader.foff(opt_t, 0)]) if opt_t and reader.foff(opt_t, 0) else 0
                axes_arr = get_const(ins[1]).astype(np.int64).reshape(-1)
                axes_name = add_const(next_name("mean_axes"), axes_arr)
                nodes.append(
                    helper.make_node(
                        "ReduceMean",
                        [get_in(ins[0]), axes_name],
                        [set_out(outs[0])],
                        name=next_name("ReduceMean"),
                        keepdims=keep_dims,
                    )
                )
            elif code == 49:  # SPLIT
                # TFLite SPLIT: ins = [axis, value]
                axis = int(get_const(ins[0]).reshape(-1)[0])
                x = get_in(ins[1])
                split_sizes = np.array([reader.tensor_shape(o)[axis] for o in outs], dtype=np.int64)
                sp_name = add_const(next_name("split_sizes"), split_sizes)
                out_names = [set_out(o) for o in outs]
                nodes.append(
                    helper.make_node("Split", [x, sp_name], out_names, name=next_name("Split"), axis=axis)
                )
            elif code == 65:  # SLICE
                # TFLite SLICE: ins = [input, begin, size]
                x = get_in(ins[0])
                in_shape = reader.tensor_shape(ins[0])
                begins = get_const(ins[1]).astype(np.int64).reshape(-1)
                sizes = get_const(ins[2]).astype(np.int64).reshape(-1)
                ends = np.array(
                    [in_shape[k] if sizes[k] == -1 else begins[k] + sizes[k] for k in range(len(begins))],
                    dtype=np.int64,
                )
                axes = np.arange(len(begins), dtype=np.int64)
                b_name = add_const(next_name("slice_starts"), begins)
                e_name = add_const(next_name("slice_ends"), ends)
                a_name = add_const(next_name("slice_axes"), axes)
                nodes.append(
                    helper.make_node("Slice", [x, b_name, e_name, a_name], [set_out(outs[0])], name=next_name("Slice"))
                )
            elif code == 83:  # PACK -> Unsqueeze + Concat
                values_count = reader.i32(reader.foff(opt_t, 0)) if opt_t and reader.foff(opt_t, 0) else len(ins)
                axis = reader.i32(reader.foff(opt_t, 1)) if opt_t and reader.foff(opt_t, 1) else 0
                in_rank = len(reader.tensor_shape(ins[0]))
                if axis < 0:
                    axis = axis + in_rank + 1
                ax_name = add_const(next_name("unsq_axis"), np.array([axis], dtype=np.int64))
                unsq_outs = []
                for k in range(values_count):
                    u_out = next_name("pack_u")
                    nodes.append(helper.make_node("Unsqueeze", [get_in(ins[k]), ax_name], [u_out], name=next_name("Unsqueeze")))
                    unsq_outs.append(u_out)
                nodes.append(helper.make_node("Concat", unsq_outs, [set_out(outs[0])], name=next_name("Pack"), axis=axis))
            else:
                raise NotImplementedError(f"Unsupported TFLite opcode {code} at op_idx={op_idx}")

        # Build graph inputs & outputs matching official signature names
        # Subgraph 0 outputs: [2604: expr 383, 2658: rotmats 4x3x3, 2679: trans 3, 2603: id 253]
        sig_out_names = {
            2604: "expression.coefficients",
            2603: "identity.coefficients",
            2658: "rotations.rotmats",
            2679: "translation.camera",
        }
        # Re-map final output node outputs via Identity (cleanest, zero risk of collision)
        graph_outputs = []
        for out_ti in [2604, 2603, 2658, 2679]:
            if out_ti not in reader.outputs:
                raise RuntimeError(f"Expected output tensor {out_ti} not found in subgraph outputs {reader.outputs}")
            src_name = tensor_names[out_ti]
            dst_name = sig_out_names[out_ti]
            nodes.append(helper.make_node("Identity", [src_name], [dst_name], name=next_name("Out")))
            graph_outputs.append(
                helper.make_tensor_value_info(dst_name, TensorProto.FLOAT, reader.tensor_shape(out_ti))
            )

        graph_inputs = [
            helper.make_tensor_value_info("color_image", TensorProto.UINT8, reader.tensor_shape(in_ti))
        ]

        graph = helper.make_graph(
            nodes,
            "gmr_head_v4_inference",
            graph_inputs,
            graph_outputs,
            initializer=list(initializers.values()),
        )
        model = helper.make_model(
            graph,
            producer_name="gnm-native-converter",
            opset_imports=[helper.make_opsetid("", 20)],
        )
        model.ir_version = 10
        stats["onnx_nodes"] = len(nodes)
        stats["onnx_initializers"] = len(initializers)
        return model, stats
    finally:
        reader.close()


def load_crop_252(image_path: Path) -> np.ndarray:
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = img.crop((left, top, left + side, top + side)).resize((252, 252), Image.BILINEAR)
    return np.asarray(crop, dtype=np.uint8)[None, ...]


def verify_against_litert(tflite_path: Path, onnx_path: Path, image_paths: list[Path], ref_out_path: Path) -> None:
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter

    print(f"\nLoading TFLite reference interpreter ({tflite_path.name})...")
    interp = Interpreter(model_path=str(tflite_path))
    runner = interp.get_signature_runner("inference")

    print(f"Loading ONNX Runtime CPU session ({onnx_path.name})...")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    out_keys = [
        "expression.coefficients",
        "identity.coefficients",
        "rotations.rotmats",
        "translation.camera",
    ]
    ref_dump: dict[str, np.ndarray] = {}
    worst_err = 0.0

    for img_path in image_paths:
        arr_u8 = load_crop_252(img_path)
        stem = img_path.stem
        ref_dump[f"{stem}__input_u8"] = arr_u8

        t0 = time.perf_counter()
        tfl_outs = runner(color_image=arr_u8)
        t_tfl = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        onnx_list = sess.run(out_keys, {"color_image": arr_u8})
        t_onnx = (time.perf_counter() - t0) * 1000.0
        onnx_outs = dict(zip(out_keys, onnx_list))

        print(f"\n=== {img_path.name} (TFLite CPU: {t_tfl:.1f} ms | ONNX CPU: {t_onnx:.1f} ms) ===")
        for k in out_keys:
            ref = tfl_outs[k].astype(np.float32)
            got = onnx_outs[k].astype(np.float32)
            ref_dump[f"{stem}__{k}"] = ref
            diff = np.abs(got - ref)
            max_e = float(np.max(diff))
            mean_e = float(np.mean(diff))
            rel_l2 = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
            worst_err = max(worst_err, max_e)
            print(f"  {k:<24s} shape={str(list(ref.shape)):<14s} max_err={max_e:.3e}  mean_err={mean_e:.3e}  rel_l2={rel_l2:.3e}")

    np.savez(ref_out_path, **ref_dump)
    print(f"\nSaved TFLite reference outputs to {ref_out_path}")
    print(f"Overall worst max_abs_err across all outputs: {worst_err:.3e}")
    if worst_err > 1e-3:
        print("WARNING: max_abs_err > 1e-3! Inspect converter accuracy.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert gmr_head TFLite to FP32 ONNX (external data)")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument(
        "--verify-images",
        type=Path,
        nargs="*",
        default=[Path("public/samples/image_01.jpg"), Path("public/samples/image_03.jpg")],
    )
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    tflite_path = args.cache_dir / "model.tflite"
    onnx_path = args.cache_dir / "gmr_head_fp32.onnx"
    data_name = "gmr_head_fp32.onnx.data"
    data_path = args.cache_dir / data_name
    ref_path = args.cache_dir / "tflite_ref.npz"

    if data_path.exists():
        data_path.unlink()

    t0 = time.perf_counter()
    print(f"Converting {tflite_path} -> {onnx_path} ...")
    model, stats = convert_gmr_to_onnx(tflite_path)
    print(f"Conversion stats: {stats}")

    print(f"Saving ONNX model with external data ({data_name})...")
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    del model
    elapsed = time.perf_counter() - t0
    print(
        f"Saved in {elapsed:.1f}s: {onnx_path.name}={onnx_path.stat().st_size / 1e6:.2f} MB, "
        f"{data_name}={data_path.stat().st_size / 1e6:.2f} MB"
    )

    print("Validating ONNX model with onnx.checker.check_model...")
    onnx.checker.check_model(str(onnx_path))
    print("ONNX checker PASSED!")

    if not args.skip_verify:
        existing = [p for p in args.verify_images if p.exists()]
        if existing:
            verify_against_litert(tflite_path, onnx_path, existing, ref_path)
        else:
            print("No verify images found; skipping LiteRT verification.")


if __name__ == "__main__":
    main()
