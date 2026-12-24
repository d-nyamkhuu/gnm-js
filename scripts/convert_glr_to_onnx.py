#!/usr/bin/env python3
"""
Converts Google's Apache-2.0 `glr_head_small/model.tflite` (v4.0) to ONNX
(FP32 and mixed-precision FP16 with FP32 coordinate/variance decode head) and
verifies numerical accuracy against `ai-edge-litert` on bundled test portraits.
"""

from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# TFLite TensorType enum
TFL_FLOAT32 = 0
TFL_INT32 = 2
TFL_UINT8 = 3
TFL_BOOL = 6

# TFLite ActivationFunctionType enum
ACT_NONE = 0
ACT_RELU = 1
ACT_RELU_N1_TO_1 = 2
ACT_RELU6 = 3


class TfliteReader:
    def __init__(self, data: bytes):
        self.buf = data
        self.root = self.u32(0)
        self.opcodes = self.tvec(self.root, 1)
        self.buffers = self.tvec(self.root, 4)
        self.sg = self.tvec(self.root, 2)[0]
        self.tensors = self.tvec(self.sg, 0)
        self.inputs = self.ivec(self.sg, 1)
        self.outputs = self.ivec(self.sg, 2)
        self.ops = self.tvec(self.sg, 3)

    def u16(self, o: int) -> int:
        return struct.unpack_from("<H", self.buf, o)[0]

    def i32(self, o: int) -> int:
        return struct.unpack_from("<i", self.buf, o)[0]

    def u32(self, o: int) -> int:
        return struct.unpack_from("<I", self.buf, o)[0]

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
        if not pd:
            return None
        v = pd + self.u32(pd)
        n = self.u32(v)
        if n == 0:
            return None
        raw = self.buf[v + 4 : v + 4 + n]
        tp = self.tensor_type(ti)
        shape = self.tensor_shape(ti)
        dtype = {
            TFL_FLOAT32: np.float32,
            TFL_INT32: np.int32,
            TFL_UINT8: np.uint8,
            TFL_BOOL: np.bool_,
        }[tp]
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


def calc_same_pads(
    in_h: int, in_w: int, kh: int, kw: int, sh: int, sw: int
) -> list[int]:
    out_h = math.ceil(in_h / sh)
    out_w = math.ceil(in_w / sw)
    pad_h = max((out_h - 1) * sh + kh - in_h, 0)
    pad_w = max((out_w - 1) * sw + kw - in_w, 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return [pad_top, pad_left, pad_bottom, pad_right]


def convert_tflite_to_onnx(tflite_path: Path, fp16_backbone: bool = False) -> onnx.ModelProto:
    reader = TfliteReader(tflite_path.read_bytes())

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

    # Pre-load all constant tensors
    for ti in range(len(reader.tensors)):
        arr = reader.tensor_data(ti)
        if arr is not None:
            const_arrays[ti] = arr
            tname = f"c_{ti}"
            tensor_names[ti] = tname
        else:
            tensor_names[ti] = f"t_{ti}"

    # Graph input is ImageNet-normalized NHWC float32 [1, 448, 448, 3].
    # Standard ONNX Conv + Relu lets ORT WebGPU (`preferredLayout: 'NHWC'`)
    # automatically cancel the input transpose and fuse all 33 Conv+Relu layers
    # into `NhwcFusedConv` (`Conv<true, true>` -> conv2d_mm tiled FP16 vec4 shaders!).
    nchw_cache: dict[str, str] = {}
    nhwc_cache: dict[str, str] = {}
    tensor_is_fp16: set[str] = set()

    if fp16_backbone:
        nodes.append(helper.make_node("Cast", ["image_nhwc"], ["t_321"], to=TensorProto.FLOAT16))
        tensor_is_fp16.add("t_321")
    else:
        nodes.append(helper.make_node("Identity", ["image_nhwc"], ["t_321"]))

    def ensure_const_init(ti: int, cast_fp16: bool = False) -> str:
        arr = const_arrays[ti]
        if cast_fp16 and arr.dtype == np.float32:
            name = f"c_{ti}_f16"
            add_const(name, arr.astype(np.float16))
            tensor_is_fp16.add(name)
            return name
        name = f"c_{ti}"
        add_const(name, arr)
        return name

    def get_in(ti: int, want_fp16: bool) -> str:
        if ti in const_arrays:
            return ensure_const_init(ti, cast_fp16=want_fp16)
        name = tensor_names[ti]
        is_16 = name in tensor_is_fp16
        if want_fp16 and not is_16 and reader.tensor_type(ti) == TFL_FLOAT32:
            casted = next_name(f"{name}_to16")
            nodes.append(helper.make_node("Cast", [name], [casted], to=TensorProto.FLOAT16))
            tensor_is_fp16.add(casted)
            return casted
        if not want_fp16 and is_16:
            casted = next_name(f"{name}_to32")
            nodes.append(helper.make_node("Cast", [name], [casted], to=TensorProto.FLOAT))
            return casted
        return name

    def to_nchw(name: str, is_16: bool) -> str:
        if name in nchw_cache:
            return nchw_cache[name]
        out = next_name("nchw")
        nodes.append(helper.make_node("Transpose", [name], [out], perm=[0, 3, 1, 2]))
        if is_16:
            tensor_is_fp16.add(out)
        nchw_cache[name] = out
        nhwc_cache[out] = name
        return out

    def to_nhwc(name: str, out_name: str, is_16: bool) -> str:
        nodes.append(helper.make_node("Transpose", [name], [out_name], perm=[0, 2, 3, 1]))
        if is_16:
            tensor_is_fp16.add(out_name)
        nchw_cache[out_name] = name
        nhwc_cache[name] = out_name
        return out_name

    def apply_fused_act(src: str, dst: str, act: int, is_16: bool) -> None:
        if act == ACT_NONE:
            if src != dst:
                nodes.append(helper.make_node("Identity", [src], [dst]))
                if is_16:
                    tensor_is_fp16.add(dst)
        elif act == ACT_RELU:
            nodes.append(helper.make_node("Relu", [src], [dst]))
            if is_16:
                tensor_is_fp16.add(dst)
        else:
            raise NotImplementedError(f"Unsupported activation code {act}")

    FP32_HEAD_START_OP = 562
    TAIL_STOP_OP = 565

    # Pre-detect ALL 19 LayerNorm blocks (15 private + 4 shared prefixes -> 25 LayerNormalization ops)
    ops_list = reader.ops
    consumers: dict[int, set[int]] = {}
    for oi, op in enumerate(ops_list):
        if oi < 4 or oi >= TAIL_STOP_OP:
            continue
        for ti in reader.ivec(op, 1):
            if ti >= 0:
                consumers.setdefault(ti, set()).add(oi)

    def intermediates_private(start: int, length: int) -> bool:
        end = start + length
        for k in range(length - 1):
            out_t = reader.ivec(ops_list[start + k], 2)[0]
            if any(c < start or c >= end for c in consumers.get(out_t, ())):
                return False
        return True

    ln_starts: dict[int, tuple[int, float, int, int, int]] = {}
    ln_skip: set[int] = set()
    shared_ln_norm: dict[tuple[int, int], tuple[int, float]] = {}

    i = 4
    while i < TAIL_STOP_OP:
        if i + 9 < TAIL_STOP_OP:
            codes10 = [reader.op_code(ops_list[i + k]) for k in range(10)]
            if codes10 == [40, 41, 18, 40, 0, 22, 76, 18, 18, 0] and intermediates_private(i, 10):
                ins0 = reader.ivec(ops_list[i], 1)
                ins4 = reader.ivec(ops_list[i + 4], 1)
                ins7 = reader.ivec(ops_list[i + 7], 1)
                ins9 = reader.ivec(ops_list[i + 9], 1)
                out9 = reader.ivec(ops_list[i + 9], 2)[0]
                eps_arr = const_arrays.get(ins4[1])
                gamma_arr = const_arrays.get(ins7[1])
                beta_arr = const_arrays.get(ins9[1])
                if eps_arr is not None and gamma_arr is not None and beta_arr is not None:
                    ln_starts[i] = (ins0[0], float(eps_arr.reshape(-1)[0]), ins7[1], ins9[1], out9)
                    for k in range(1, 10):
                        ln_skip.add(i + k)
                    i += 10
                    continue
        if i + 12 < TAIL_STOP_OP:
            codes13 = [reader.op_code(ops_list[i + k]) for k in range(13)]
            if codes13 == [18, 40, 40, 18, 41, 22, 41, 0, 22, 76, 18, 18, 0]:
                ins0 = reader.ivec(ops_list[i], 1)
                ins7 = reader.ivec(ops_list[i + 7], 1)
                ins10 = reader.ivec(ops_list[i + 10], 1)
                ins12 = reader.ivec(ops_list[i + 12], 1)
                out12 = reader.ivec(ops_list[i + 12], 2)[0]
                eps_arr = const_arrays.get(ins7[1])
                gamma_arr = const_arrays.get(ins10[1])
                beta_arr = const_arrays.get(ins12[1])
                if (
                    ins0[0] == ins0[1]
                    and eps_arr is not None
                    and gamma_arr is not None
                    and beta_arr is not None
                ):
                    eps_val = float(eps_arr.reshape(-1)[0])
                    if intermediates_private(i, 13):
                        ln_starts[i] = (ins0[0], eps_val, ins10[1], ins12[1], out12)
                        for k in range(1, 13):
                            ln_skip.add(i + k)
                        i += 13
                        continue
                    else:
                        diff_ti = reader.ivec(ops_list[i + 6], 2)[0]
                        inv_std_ti = reader.ivec(ops_list[i + 9], 2)[0]
                        shared_ln_norm[(diff_ti, inv_std_ti)] = (ins0[0], eps_val)
                        for k in range(10):
                            ln_skip.add(i + k)
                        i += 10
                        continue
        i += 1

    for j in range(4, TAIL_STOP_OP - 2):
        if j in ln_skip or j in ln_starts:
            continue
        if [reader.op_code(ops_list[j + k]) for k in range(3)] == [18, 18, 0]:
            ins_a = reader.ivec(ops_list[j], 1)
            out_a = reader.ivec(ops_list[j], 2)[0]
            ins_b = reader.ivec(ops_list[j + 1], 1)
            out_b = reader.ivec(ops_list[j + 1], 2)[0]
            ins_c = reader.ivec(ops_list[j + 2], 1)
            out_c = reader.ivec(ops_list[j + 2], 2)[0]
            key = (ins_b[0], ins_a[0])
            if (
                key in shared_ln_norm
                and ins_b[1] == out_a
                and ins_c[0] == out_b
                and ins_a[1] in const_arrays
                and ins_c[1] in const_arrays
            ):
                x_ti, eps_val = shared_ln_norm[key]
                ln_starts[j] = (x_ti, eps_val, ins_a[1], ins_c[1], out_c)
                ln_skip.add(j + 1)
                ln_skip.add(j + 2)

    print(f"  Detected and fused {len(ln_starts)} LayerNormalization ops ({len(shared_ln_norm)} shared prefixes)")

    for op_idx in range(4, TAIL_STOP_OP):
        if op_idx in ln_skip:
            continue
        op = ops_list[op_idx]

        use_fp16 = fp16_backbone and (op_idx < FP32_HEAD_START_OP)

        if op_idx in ln_starts:
            x_ti, eps_val, gamma_ti, beta_ti, ln_out_ti = ln_starts[op_idx]
            x = get_in(x_ti, want_fp16=use_fp16)
            g_arr = const_arrays[gamma_ti].reshape(-1).copy()
            b_arr = const_arrays[beta_ti].reshape(-1).copy()
            if use_fp16:
                g_arr = g_arr.astype(np.float16)
                b_arr = b_arr.astype(np.float16)
            g_name = add_const(next_name(f"ln_g_{gamma_ti}"), g_arr)
            b_name = add_const(next_name(f"ln_b_{beta_ti}"), b_arr)
            ln_out_name = tensor_names[ln_out_ti]
            nodes.append(
                helper.make_node(
                    "LayerNormalization",
                    [x, g_name, b_name],
                    [ln_out_name],
                    axis=-1,
                    epsilon=eps_val,
                )
            )
            if use_fp16:
                tensor_is_fp16.add(ln_out_name)
            continue

        code = reader.op_code(op)
        ins = reader.ivec(op, 1)
        outs = reader.ivec(op, 2)
        opt = reader.op_opt_table(op)

        out_ti = outs[0]
        out_name = tensor_names[out_ti]
        out_is_float = reader.tensor_type(out_ti) == TFL_FLOAT32
        out_fp16 = use_fp16 and out_is_float

        if code in (0, 18, 41, 42):  # ADD, MUL, SUB, DIV
            op_type = {0: "Add", 18: "Mul", 41: "Sub", 42: "Div"}[code]
            act = reader.buf[reader.foff(opt, 0)] if (opt and reader.foff(opt, 0)) else ACT_NONE
            a = get_in(ins[0], want_fp16=use_fp16)
            b = get_in(ins[1], want_fp16=use_fp16)
            if (
                len(reader.tensor_shape(out_ti)) == 4
                and a in nchw_cache
                and b in nchw_cache
                and reader.tensor_shape(ins[0]) == reader.tensor_shape(ins[1])
            ):
                mid = next_name(op_type.lower())
                nodes.append(helper.make_node(op_type, [nchw_cache[a], nchw_cache[b]], [mid]))
                if out_fp16:
                    tensor_is_fp16.add(mid)
                if act != ACT_NONE:
                    mid2 = next_name("act")
                    apply_fused_act(mid, mid2, act, out_fp16)
                    mid = mid2
                to_nhwc(mid, out_name, out_fp16)
            else:
                if act == ACT_NONE:
                    nodes.append(helper.make_node(op_type, [a, b], [out_name]))
                    if out_fp16:
                        tensor_is_fp16.add(out_name)
                else:
                    mid = next_name(op_type.lower())
                    nodes.append(helper.make_node(op_type, [a, b], [mid]))
                    if out_fp16:
                        tensor_is_fp16.add(mid)
                    apply_fused_act(mid, out_name, act, out_fp16)
            continue

        if code == 3:  # Standard ONNX Conv + Relu (auto-transformed to NhwcFusedConv on WebGPU!)
            pad_mode = reader.buf[reader.foff(opt, 0)] if reader.foff(opt, 0) else 0
            sw = reader.i32(reader.foff(opt, 1)) if reader.foff(opt, 1) else 1
            sh = reader.i32(reader.foff(opt, 2)) if reader.foff(opt, 2) else 1
            act = reader.buf[reader.foff(opt, 3)] if reader.foff(opt, 3) else 0
            dw = reader.i32(reader.foff(opt, 4)) if reader.foff(opt, 4) else 1
            dh = reader.i32(reader.foff(opt, 5)) if reader.foff(opt, 5) else 1

            x_nhwc = get_in(ins[0], want_fp16=use_fp16)
            x_nchw = to_nchw(x_nhwc, use_fp16)

            w_arr = np.transpose(const_arrays[ins[1]], (0, 3, 1, 2)).copy()
            if use_fp16:
                w_arr = w_arr.astype(np.float16)
            w_name = add_const(next_name(f"w_conv_{ins[1]}"), w_arr)

            conv_ins = [x_nchw, w_name]
            if len(ins) > 2 and ins[2] >= 0:
                b_arr = const_arrays[ins[2]].copy()
                if use_fp16:
                    b_arr = b_arr.astype(np.float16)
                b_name = add_const(next_name(f"b_conv_{ins[2]}"), b_arr)
                conv_ins.append(b_name)

            _, in_h, in_w, _ = reader.tensor_shape(ins[0])
            kh, kw = w_arr.shape[2], w_arr.shape[3]
            pads = calc_same_pads(in_h, in_w, kh, kw, sh, sw) if pad_mode == 0 else [0, 0, 0, 0]

            conv_out = next_name("conv_nchw")
            nodes.append(
                helper.make_node(
                    "Conv",
                    conv_ins,
                    [conv_out],
                    kernel_shape=[kh, kw],
                    strides=[sh, sw],
                    dilations=[dh, dw],
                    pads=pads,
                )
            )
            if out_fp16:
                tensor_is_fp16.add(conv_out)
            if act != ACT_NONE:
                act_out = next_name("conv_act")
                apply_fused_act(conv_out, act_out, act, out_fp16)
                conv_out = act_out
            to_nhwc(conv_out, out_name, out_fp16)
            continue

        if code == 4:  # Standard ONNX Depthwise Conv + Relu (auto-transformed to NhwcFusedConv!)
            pad_mode = reader.buf[reader.foff(opt, 0)] if reader.foff(opt, 0) else 0
            sw = reader.i32(reader.foff(opt, 1)) if reader.foff(opt, 1) else 1
            sh = reader.i32(reader.foff(opt, 2)) if reader.foff(opt, 2) else 1
            dm = reader.i32(reader.foff(opt, 3)) if reader.foff(opt, 3) else 1
            act = reader.buf[reader.foff(opt, 4)] if reader.foff(opt, 4) else 0
            dw = reader.i32(reader.foff(opt, 5)) if reader.foff(opt, 5) else 1
            dh = reader.i32(reader.foff(opt, 6)) if reader.foff(opt, 6) else 1
            assert dm == 1, f"Expected depth_multiplier=1, got {dm}"

            x_nhwc = get_in(ins[0], want_fp16=use_fp16)
            x_nchw = to_nchw(x_nhwc, use_fp16)

            w_arr = np.transpose(const_arrays[ins[1]], (3, 0, 1, 2)).copy()
            c_out = w_arr.shape[0]
            if use_fp16:
                w_arr = w_arr.astype(np.float16)
            w_name = add_const(next_name(f"w_dw_{ins[1]}"), w_arr)

            conv_ins = [x_nchw, w_name]
            if len(ins) > 2 and ins[2] >= 0:
                b_arr = const_arrays[ins[2]].copy()
                if use_fp16:
                    b_arr = b_arr.astype(np.float16)
                b_name = add_const(next_name(f"b_dw_{ins[2]}"), b_arr)
                conv_ins.append(b_name)

            _, in_h, in_w, _ = reader.tensor_shape(ins[0])
            kh, kw = w_arr.shape[2], w_arr.shape[3]
            pads = calc_same_pads(in_h, in_w, kh, kw, sh, sw) if pad_mode == 0 else [0, 0, 0, 0]

            conv_out = next_name("dw_nchw")
            nodes.append(
                helper.make_node(
                    "Conv",
                    conv_ins,
                    [conv_out],
                    kernel_shape=[kh, kw],
                    strides=[sh, sw],
                    dilations=[dh, dw],
                    pads=pads,
                    group=c_out,
                )
            )
            if out_fp16:
                tensor_is_fp16.add(conv_out)
            if act != ACT_NONE:
                act_out = next_name("dw_act")
                apply_fused_act(conv_out, act_out, act, out_fp16)
                conv_out = act_out
            to_nhwc(conv_out, out_name, out_fp16)
            continue

        if code == 9:  # Clean MatMul + Add (zero extra Reshape overhead on WebGPU)
            x = get_in(ins[0], want_fp16=use_fp16)
            w_arr = np.transpose(const_arrays[ins[1]], (1, 0)).copy()
            if use_fp16:
                w_arr = w_arr.astype(np.float16)
            w_name = add_const(next_name(f"w_fc_{ins[1]}"), w_arr)
            mm_out = next_name("fc_mm")
            nodes.append(helper.make_node("MatMul", [x, w_name], [mm_out]))
            if out_fp16:
                tensor_is_fp16.add(mm_out)
            if len(ins) > 2 and ins[2] >= 0:
                b_name = get_in(ins[2], want_fp16=use_fp16)
                nodes.append(helper.make_node("Add", [mm_out, b_name], [out_name]))
            else:
                nodes.append(helper.make_node("Identity", [mm_out], [out_name]))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 22:  # RESHAPE
            x = get_in(ins[0], want_fp16=use_fp16)
            target_shape = np.array(reader.tensor_shape(out_ti), dtype=np.int64)
            shape_name = add_const(next_name("shape"), target_shape)
            nodes.append(helper.make_node("Reshape", [x, shape_name], [out_name]))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 39:  # TRANSPOSE
            x = get_in(ins[0], want_fp16=use_fp16)
            perm = [int(v) for v in const_arrays[ins[1]].tolist()]
            nodes.append(helper.make_node("Transpose", [x], [out_name], perm=perm))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 25:  # SOFTMAX
            x = get_in(ins[0], want_fp16=use_fp16)
            nodes.append(helper.make_node("Softmax", [x], [out_name], axis=-1))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 126:  # BATCH_MATMUL
            adj_x = bool(reader.buf[reader.foff(opt, 0)]) if (opt and reader.foff(opt, 0)) else False
            adj_y = bool(reader.buf[reader.foff(opt, 1)]) if (opt and reader.foff(opt, 1)) else False
            x = get_in(ins[0], want_fp16=use_fp16)
            y = get_in(ins[1], want_fp16=use_fp16)
            if adj_x:
                r = len(reader.tensor_shape(ins[0]))
                perm = list(range(r - 2)) + [r - 1, r - 2]
                xt = next_name("bmm_tx")
                nodes.append(helper.make_node("Transpose", [x], [xt], perm=perm))
                if use_fp16:
                    tensor_is_fp16.add(xt)
                x = xt
            if adj_y:
                r = len(reader.tensor_shape(ins[1]))
                perm = list(range(r - 2)) + [r - 1, r - 2]
                yt = next_name("bmm_ty")
                nodes.append(helper.make_node("Transpose", [y], [yt], perm=perm))
                if use_fp16:
                    tensor_is_fp16.add(yt)
                y = yt
            nodes.append(helper.make_node("MatMul", [x, y], [out_name]))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 150:  # GELU (native opset 20 Gelu with approximate="tanh")
            x = get_in(ins[0], want_fp16=use_fp16)
            nodes.append(helper.make_node("Gelu", [x], [out_name], approximate="tanh"))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 2:  # CONCATENATION
            axis = reader.i32(reader.foff(opt, 0)) if (opt and reader.foff(opt, 0)) else 0
            c_ins = [get_in(i, want_fp16=use_fp16) for i in ins]
            nodes.append(helper.make_node("Concat", c_ins, [out_name], axis=axis))
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        raise NotImplementedError(f"Unhandled TFLite op code {code} at op#{op_idx}")

    # Outputs: t_880 (raw warped coords [1, 729, 2]) and t_879 (raw log variances [1, 729, 1])
    nodes.append(helper.make_node("Identity", [get_in(880, False)], ["raw_coords"]))
    nodes.append(helper.make_node("Identity", [get_in(879, False)], ["raw_log_vars"]))

    # Prune dead Transpose nodes
    used: set[str] = {"raw_coords", "raw_log_vars"}
    pruned_rev: list[onnx.NodeProto] = []
    for node in reversed(nodes):
        if any(o in used for o in node.output):
            pruned_rev.append(node)
            for inp in node.input:
                if inp:
                    used.add(inp)
    pruned_nodes = list(reversed(pruned_rev))
    used_inits = [tp for name, tp in initializers.items() if name in used]

    graph = helper.make_graph(
        pruned_nodes,
        "glr_head_small_v4_nhwc",
        inputs=[helper.make_tensor_value_info("image_nhwc", TensorProto.FLOAT, [1, 448, 448, 3])],
        outputs=[
            helper.make_tensor_value_info("raw_coords", TensorProto.FLOAT, [1, 729, 2]),
            helper.make_tensor_value_info("raw_log_vars", TensorProto.FLOAT, [1, 729, 1]),
        ],
        initializer=used_inits,
    )

    model = helper.make_model(
        graph,
        producer_name="gnm-tracker-converter",
        opset_imports=[helper.make_opsetid("", 20)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)

    if fp16_backbone:
        model = fuse_transformer_contrib_ops(model)

    return model


def fuse_transformer_contrib_ops(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Fuses all 9 Multi-Head Attention blocks into `com.microsoft.MultiHeadAttention`,
    all 10 Add+Gelu blocks into `com.microsoft.BiasGelu`, and residual Add+LayerNorm
    blocks into `com.microsoft.SkipLayerNormalization` (447 -> 270 nodes, ~4+ ms
    faster on iOS Safari Apple Metal WebGPU with <0.05 px mean error vs TFLite).
    """
    ms = onnx.shape_inference.infer_shapes(model)
    shapes: dict[str, list[int]] = {}
    for vi in list(ms.graph.input) + list(ms.graph.value_info) + list(ms.graph.output):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    inits: dict[str, onnx.TensorProto] = {t.name: t for t in model.graph.initializer}
    for t in model.graph.initializer:
        shapes[t.name] = list(t.dims)

    def build_maps(node_list: list[onnx.NodeProto]):
        p: dict[str, tuple[int, onnx.NodeProto]] = {}
        c: dict[str, list[tuple[int, onnx.NodeProto]]] = {}
        for idx, nd in enumerate(node_list):
            for o in nd.output:
                if o:
                    p[o] = (idx, nd)
            for inp in nd.input:
                if inp:
                    c.setdefault(inp, []).append((idx, nd))
        return p, c

    def prune_dead(node_list: list[onnx.NodeProto], init_map: dict[str, onnx.TensorProto], out_names: list[str]):
        used_set = set(out_names)
        rev: list[onnx.NodeProto] = []
        for nd in reversed(node_list):
            if any(o in used_set for o in nd.output if o):
                rev.append(nd)
                for inp in nd.input:
                    if inp:
                        used_set.add(inp)
        kept_nodes = list(reversed(rev))
        kept_inits = {k: v for k, v in init_map.items() if k in used_set}
        return kept_nodes, kept_inits

    def trace_back_3d(name: str, prod_map: dict, max_hops: int = 6) -> str | None:
        cur = name
        for _ in range(max_hops):
            sh = shapes.get(cur)
            if sh and len(sh) == 3 and sh[0] == 1:
                return cur
            if cur not in prod_map:
                return None
            _, pn = prod_map[cur]
            if pn.op_type in ("Reshape", "Transpose", "Identity"):
                cur = pn.input[0]
            else:
                return None
        sh = shapes.get(cur)
        return cur if (sh and len(sh) == 3 and sh[0] == 1) else None

    nodes = list(model.graph.node)
    prod, cons = build_maps(nodes)
    skip_idx: set[int] = set()
    replacements: dict[int, list[onnx.NodeProto]] = {}
    mha_count = 0

    for i, sm in enumerate(nodes):
        if sm.op_type != "Softmax":
            continue
        sm_shape = shapes.get(sm.input[0], [])
        if len(sm_shape) != 4 or sm_shape[0] != 1:
            continue
        num_heads, sq, sk = sm_shape[1], sm_shape[2], sm_shape[3]

        qk_mm = None
        cur = sm.input[0]
        for _ in range(4):
            if cur not in prod:
                break
            pidx, pn = prod[cur]
            if pn.op_type == "MatMul":
                qk_mm = (pidx, pn)
                break
            if pn.op_type in ("Reshape", "Transpose"):
                cur = pn.input[0]
            else:
                break
        if not qk_mm:
            continue

        pv_mm = None
        cur = sm.output[0]
        for _ in range(4):
            cs = cons.get(cur, [])
            if len(cs) != 1:
                break
            cidx, cn = cs[0]
            if cn.op_type == "MatMul":
                pv_mm = (cidx, cn)
                break
            if cn.op_type in ("Reshape", "Transpose"):
                cur = cn.output[0]
            else:
                break
        if not pv_mm:
            continue

        out_node = pv_mm
        cur = pv_mm[1].output[0]
        for _ in range(5):
            sh = shapes.get(cur, [])
            if len(sh) == 3 and sh[0] == 1:
                break
            cs = cons.get(cur, [])
            if len(cs) != 1:
                break
            cidx, cn = cs[0]
            if cn.op_type in ("Reshape", "Transpose"):
                out_node = (cidx, cn)
                cur = cn.output[0]
            else:
                break

        final_out = cur
        final_sh = shapes.get(final_out, [])
        if len(final_sh) != 3 or final_sh[0] != 1 or final_sh[1] != sq:
            continue

        def resolve_3d_or_const_q(tname: str, expected_s: int) -> str | None:
            r = trace_back_3d(tname, prod)
            if r is not None:
                return r
            cur_t = tname
            for _ in range(3):
                if cur_t in inits:
                    arr = numpy_helper.to_array(inits[cur_t])
                    if arr.ndim == 3 and arr.shape[0] == num_heads and arr.shape[1] == expected_s:
                        q3d = np.transpose(arr, (1, 0, 2)).reshape(1, expected_s, -1).copy()
                        new_name = f"{cur_t}_mha3d"
                        inits[new_name] = numpy_helper.from_array(q3d, name=new_name)
                        shapes[new_name] = list(q3d.shape)
                        return new_name
                    break
                if cur_t not in prod:
                    break
                _, pn_t = prod[cur_t]
                if pn_t.op_type in ("Transpose", "Reshape", "Identity"):
                    cur_t = pn_t.input[0]
                else:
                    break
            return None

        had_qk_transpose = False
        tc = sm.input[0]
        while tc != qk_mm[1].output[0] and tc in prod:
            _, tn = prod[tc]
            if tn.op_type == "Transpose":
                had_qk_transpose = True
            tc = tn.input[0]

        if had_qk_transpose:
            k_in = resolve_3d_or_const_q(qk_mm[1].input[0], sk)
            q_in = resolve_3d_or_const_q(qk_mm[1].input[1], sq)
        else:
            q_in = resolve_3d_or_const_q(qk_mm[1].input[0], sq)
            k_in = resolve_3d_or_const_q(qk_mm[1].input[1], sk)
        if not q_in or not k_in:
            continue

        pv_a, pv_b = pv_mm[1].input[0], pv_mm[1].input[1]
        v_cand = pv_a if trace_back_3d(pv_a, prod) is not None else pv_b
        v_in = trace_back_3d(v_cand, prod)
        if not v_in:
            continue

        if shapes[q_in][1] != sq or shapes[k_in][1] != sk or shapes[v_in][1] != sk:
            continue

        replacements[out_node[0]] = [
            helper.make_node(
                "MultiHeadAttention",
                inputs=[q_in, k_in, v_in],
                outputs=[final_out],
                name=f"MHA_{mha_count}",
                domain="com.microsoft",
                num_heads=num_heads,
                scale=1.0,
            )
        ]
        skip_idx.add(out_node[0])
        mha_count += 1

    out_names = [o.name for o in model.graph.output]
    nodes1: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes):
        if i in replacements:
            nodes1.extend(replacements[i])
        elif i not in skip_idx:
            nodes1.append(n)
    nodes1, inits = prune_dead(nodes1, inits, out_names)

    # Fuse Add(x, bias_1d) + Gelu -> com.microsoft.BiasGelu
    prod, cons = build_maps(nodes1)
    skip2: set[int] = set()
    rep2: dict[int, list[onnx.NodeProto]] = {}
    bg_count = 0
    for i, n in enumerate(nodes1):
        if n.op_type == "Gelu" and n.input[0] in prod:
            pidx, pn = prod[n.input[0]]
            if pn.op_type == "Add" and len(cons.get(pn.output[0], [])) == 1:
                a, b = pn.input[0], pn.input[1]
                if b in inits and len(inits[b].dims) == 1:
                    x_in, bias_in = a, b
                elif a in inits and len(inits[a].dims) == 1:
                    x_in, bias_in = b, a
                else:
                    continue
                rep2[i] = [
                    helper.make_node(
                        "BiasGelu",
                        inputs=[x_in, bias_in],
                        outputs=list(n.output),
                        name=f"BiasGelu_{bg_count}",
                        domain="com.microsoft",
                    )
                ]
                skip2.add(pidx)
                skip2.add(i)
                bg_count += 1

    nodes2: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes1):
        if i in rep2:
            nodes2.extend(rep2[i])
        elif i not in skip2:
            nodes2.append(n)

    # Fuse Add(x, skip) + LayerNormalization -> com.microsoft.SkipLayerNormalization
    prod, cons = build_maps(nodes2)
    skip3: set[int] = set()
    rep3: dict[int, list[onnx.NodeProto]] = {}
    sln_count = 0
    for i, n in enumerate(nodes2):
        if n.op_type == "LayerNormalization" and n.input[0] in prod:
            pidx, pn = prod[n.input[0]]
            if pidx in skip3:
                continue
            if pn.op_type == "Add" and pn.input[0] not in inits and pn.input[1] not in inits:
                consumers_of_add = cons.get(pn.output[0], [])
                eps = 1e-5
                for attr in n.attribute:
                    if attr.name == "epsilon":
                        eps = attr.f
                outs = [n.output[0]] if len(consumers_of_add) == 1 else [n.output[0], "", "", pn.output[0]]
                rep3[i] = [
                    helper.make_node(
                        "SkipLayerNormalization",
                        inputs=[pn.input[0], pn.input[1], n.input[1], n.input[2]],
                        outputs=outs,
                        name=f"SkipLN_{sln_count}",
                        domain="com.microsoft",
                        epsilon=eps,
                    )
                ]
                skip3.add(pidx)
                skip3.add(i)
                sln_count += 1

    nodes3: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes2):
        if i in rep3:
            nodes3.extend(rep3[i])
        elif i not in skip3:
            nodes3.append(n)

    # Pass 3b: Eliminate trivial Identity passthroughs (except graph outputs) before further pattern matching
    def eliminate_identities(node_list: list[onnx.NodeProto], graph_outputs: set[str]) -> list[onnx.NodeProto]:
        alias: dict[str, str] = {}
        kept: list[onnx.NodeProto] = []
        for nd in node_list:
            for k in range(len(nd.input)):
                inp = nd.input[k]
                while inp in alias:
                    inp = alias[inp]
                nd.input[k] = inp
            if nd.op_type == "Identity" and nd.output[0] not in graph_outputs:
                alias[nd.output[0]] = nd.input[0]
            else:
                kept.append(nd)
        # Also fuse trailing Identity(x) -> graph_output by renaming producer's output directly
        prod_local, cons_local = build_maps(kept)
        drop: set[int] = set()
        for idx, nd in enumerate(kept):
            if nd.op_type == "Identity" and nd.output[0] in graph_outputs:
                src = nd.input[0]
                if src in prod_local and len(cons_local.get(src, [])) == 1 and src not in graph_outputs:
                    _, pnd = prod_local[src]
                    for k in range(len(pnd.output)):
                        if pnd.output[k] == src:
                            pnd.output[k] = nd.output[0]
                    drop.add(idx)
        return [nd for idx, nd in enumerate(kept) if idx not in drop]

    nodes3 = eliminate_identities(nodes3, set(out_names))
    nodes3, inits = prune_dead(nodes3, inits, out_names)

    # Pass 3c: Fuse Add(x, const_3d_pos_embed) + LayerNormalization -> SkipLayerNormalization
    prod, cons = build_maps(nodes3)
    skip3c: set[int] = set()
    rep3c: dict[int, list[onnx.NodeProto]] = {}
    pos_sln_count = 0
    for i, n in enumerate(nodes3):
        if n.op_type == "LayerNormalization" and n.input[0] in prod:
            pidx, pn = prod[n.input[0]]
            if pn.op_type == "Add" and len(cons.get(pn.output[0], [])) == 1:
                a, b = pn.input[0], pn.input[1]
                # Check for 3D constant skip tensor matching activation shape [1, S, H]
                const_in = b if (b in inits and len(inits[b].dims) == 3) else (a if (a in inits and len(inits[a].dims) == 3) else None)
                act_in = a if const_in == b else b
                if const_in is not None and act_in not in inits:
                    eps = 1e-5
                    for attr in n.attribute:
                        if attr.name == "epsilon":
                            eps = attr.f
                    rep3c[i] = [
                        helper.make_node(
                            "SkipLayerNormalization",
                            inputs=[act_in, const_in, n.input[1], n.input[2]],
                            outputs=[n.output[0]],
                            name=f"SkipLN_pos_{pos_sln_count}",
                            domain="com.microsoft",
                            epsilon=eps,
                        )
                    ]
                    skip3c.add(pidx)
                    skip3c.add(i)
                    pos_sln_count += 1

    nodes3c: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes3):
        if i in rep3c:
            nodes3c.extend(rep3c[i])
        elif i not in skip3c:
            nodes3c.append(n)
    nodes3c, inits = prune_dead(nodes3c, inits, out_names)

    # Pass 4: Absorb preceding 1D bias Add(x, bias_1d) into SkipLayerNormalization input #4 (`bias`)
    prod, cons = build_maps(nodes3c)
    skip4: set[int] = set()
    sln_bias_count = 0
    for i, n in enumerate(nodes3c):
        if n.op_type == "SkipLayerNormalization" and len(n.input) == 4:
            for slot in (0, 1):
                inp_name = n.input[slot]
                if inp_name in prod and len(cons.get(inp_name, [])) == 1:
                    pidx, pn = prod[inp_name]
                    if pn.op_type == "Add" and pidx not in skip4:
                        a, b = pn.input[0], pn.input[1]
                        if b in inits and len(inits[b].dims) == 1 and a not in inits:
                            x_in, b_in = a, b
                        elif a in inits and len(inits[a].dims) == 1 and b not in inits:
                            x_in, b_in = b, a
                        else:
                            continue
                        n.input[slot] = x_in
                        n.input.append(b_in)
                        skip4.add(pidx)
                        sln_bias_count += 1
                        break

    nodes4 = [n for i, n in enumerate(nodes3c) if i not in skip4]
    nodes4, inits = prune_dead(nodes4, inits, out_names)

    # Pass 5: Absorb Q/K/V 1D bias Adds into MultiHeadAttention input #3 (`bias`),
    # and pack self-attention Q/K/V MatMuls + biases into `com.microsoft.Attention`
    prod, cons = build_maps(nodes4)
    skip5: set[int] = set()
    rep5: dict[int, list[onnx.NodeProto]] = {}
    mha_bias_count = 0
    attn_packed_count = 0

    def unpack_add_bias(tname: str) -> tuple[int, str, str] | None:
        if tname not in prod or len(cons.get(tname, [])) != 1:
            return None
        pidx, pn = prod[tname]
        if pn.op_type != "Add" or pidx in skip5:
            return None
        a, b = pn.input[0], pn.input[1]
        if b in inits and len(inits[b].dims) == 1 and a not in inits:
            return pidx, a, b
        if a in inits and len(inits[a].dims) == 1 and b not in inits:
            return pidx, b, a
        return None

    def unpack_matmul(tname: str) -> tuple[int, str, str] | None:
        if tname not in prod or len(cons.get(tname, [])) != 1:
            return None
        pidx, pn = prod[tname]
        if pn.op_type != "MatMul" or pidx in skip5:
            return None
        if pn.input[1] in inits and len(inits[pn.input[1]].dims) == 2:
            return pidx, pn.input[0], pn.input[1]
        return None

    for i, n in enumerate(nodes4):
        if n.op_type != "MultiHeadAttention" or len(n.input) != 3:
            continue
        q_in, k_in, v_in = n.input[0], n.input[1], n.input[2]
        qb = unpack_add_bias(q_in)
        kb = unpack_add_bias(k_in)
        vb = unpack_add_bias(v_in)
        if not kb or not vb:
            continue

        num_heads = 1
        scale_val = 1.0
        for attr in n.attribute:
            if attr.name == "num_heads":
                num_heads = attr.i
            elif attr.name == "scale":
                scale_val = attr.f

        kb_arr = numpy_helper.to_array(inits[kb[2]])
        vb_arr = numpy_helper.to_array(inits[vb[2]])
        if qb:
            qb_arr = numpy_helper.to_array(inits[qb[2]])
            q_src = qb[1]
        else:
            # Constant Q initializer (e.g. learned object queries [1, S_q, D]): zero bias slice for Q
            if q_in not in inits:
                continue
            q_dim = inits[q_in].dims[-1]
            qb_arr = np.zeros((q_dim,), dtype=kb_arr.dtype)
            q_src = q_in

        k_src = kb[1]
        v_src = vb[1]
        bias_cat = np.concatenate([qb_arr, kb_arr, vb_arr], axis=0).copy()
        bias_name = f"{n.name}_qkv_bias"
        inits[bias_name] = numpy_helper.from_array(bias_cat, name=bias_name)

        # Check if Q, K, V are all MatMuls sharing the exact same input tensor -> fuse into `com.microsoft.Attention`
        qmm = unpack_matmul(q_src) if qb else None
        kmm = unpack_matmul(k_src)
        vmm = unpack_matmul(v_src)
        if qmm and kmm and vmm and qmm[1] == kmm[1] == vmm[1]:
            shared_x = qmm[1]
            wq = numpy_helper.to_array(inits[qmm[2]])
            wk = numpy_helper.to_array(inits[kmm[2]])
            wv = numpy_helper.to_array(inits[vmm[2]])
            w_qkv = np.concatenate([wq, wk, wv], axis=1).copy()
            w_name = f"{n.name}_qkv_weight"
            inits[w_name] = numpy_helper.from_array(w_qkv, name=w_name)
            attrs: dict[str, Any] = {
                "num_heads": num_heads,
                "scale": scale_val,
            }
            if not (wq.shape[1] == wk.shape[1] == wv.shape[1]):
                attrs["qkv_hidden_sizes"] = [int(wq.shape[1]), int(wk.shape[1]), int(wv.shape[1])]
            rep5[i] = [
                helper.make_node(
                    "Attention",
                    inputs=[shared_x, w_name, bias_name],
                    outputs=list(n.output),
                    name=f"Attn_{attn_packed_count}",
                    domain="com.microsoft",
                    **attrs,
                )
            ]
            skip5.update([qb[0], kb[0], vb[0], qmm[0], kmm[0], vmm[0], i])
            attn_packed_count += 1
            mha_bias_count += 3
        else:
            n.input[0] = q_src
            n.input[1] = k_src
            n.input[2] = v_src
            n.input.append(bias_name)
            if qb:
                skip5.add(qb[0])
                mha_bias_count += 1
            skip5.add(kb[0])
            skip5.add(vb[0])
            mha_bias_count += 2

    nodes5: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes4):
        if i in rep5:
            nodes5.extend(rep5[i])
        elif i not in skip5:
            nodes5.append(n)
    nodes5, inits = prune_dead(nodes5, inits, out_names)

    # Pass 6: Deduplicate identical Cast ops on the same input tensor & target dtype
    cast_seen: dict[tuple[str, int], str] = {}
    cast_alias: dict[str, str] = {}
    nodes6: list[onnx.NodeProto] = []
    dedup_casts = 0
    for nd in nodes5:
        for k in range(len(nd.input)):
            inp = nd.input[k]
            if inp in cast_alias:
                nd.input[k] = cast_alias[inp]
        if nd.op_type == "Cast" and nd.output[0] not in out_names:
            to_type = next((a.i for a in nd.attribute if a.name == "to"), 0)
            key = (nd.input[0], to_type)
            if key in cast_seen:
                cast_alias[nd.output[0]] = cast_seen[key]
                dedup_casts += 1
                continue
            cast_seen[key] = nd.output[0]
        nodes6.append(nd)

    # Pass 7: Fold constant 1D biases across purely-additive iterative coordinate refinement heads
    # (Add(mm1, b1) + Add(mm2, b2) + Add(mm3, b3) + Add(mm4, b4) -> mm1 + mm2 + mm3 + (mm4 + (b1+b2+b3+b4)))
    prod, cons = build_maps(nodes6)
    folded_ref_biases = 0
    if "raw_coords" in prod:
        _, final_add = prod["raw_coords"]
        if final_add.op_type == "Add":
            # Collect all single-consumer Add(x, bias_1d[2]) leaves feeding into raw_coords via Add/Cast chain
            bias_leaves: list[tuple[int, onnx.NodeProto, str, str]] = []

            def collect_bias_leaves(tname: str) -> None:
                if tname not in prod or len(cons.get(tname, [])) != 1:
                    return
                idx_p, pn = prod[tname]
                if pn.op_type == "Cast":
                    collect_bias_leaves(pn.input[0])
                elif pn.op_type == "Add":
                    a, b = pn.input[0], pn.input[1]
                    if b in inits and list(inits[b].dims) == [2] and a not in inits:
                        bias_leaves.append((idx_p, pn, a, b))
                    elif a in inits and list(inits[a].dims) == [2] and b not in inits:
                        bias_leaves.append((idx_p, pn, b, a))
                    else:
                        collect_bias_leaves(a)
                        collect_bias_leaves(b)

            collect_bias_leaves(final_add.input[0])
            collect_bias_leaves(final_add.input[1])
            # Keep the FP32 bias leaf (last refinement head) and fold the earlier FP16 leaves into it
            fp32_leaves = [x for x in bias_leaves if inits[x[3]].data_type == TensorProto.FLOAT]
            fp16_leaves = [x for x in bias_leaves if inits[x[3]].data_type == TensorProto.FLOAT16]
            if len(fp32_leaves) == 1 and len(fp16_leaves) >= 1:
                _, _, _, target_b_name = fp32_leaves[0]
                summed_b = numpy_helper.to_array(inits[target_b_name]).astype(np.float64)
                bypass: dict[str, str] = {}
                drop7: set[int] = set()
                for idx_l, ln, x_in, b_in in fp16_leaves:
                    summed_b += numpy_helper.to_array(inits[b_in]).astype(np.float64)
                    bypass[ln.output[0]] = x_in
                    drop7.add(idx_l)
                    folded_ref_biases += 1
                inits[target_b_name] = numpy_helper.from_array(
                    summed_b.astype(np.float32), name=target_b_name
                )
                for nd in nodes6:
                    for k in range(len(nd.input)):
                        if nd.input[k] in bypass:
                            nd.input[k] = bypass[nd.input[k]]
                nodes6 = [nd for idx, nd in enumerate(nodes6) if idx not in drop7]

    nodes6, inits = prune_dead(nodes6, inits, out_names)
    print(
        f"  Fused transformer contrib ops: MHA={mha_count - attn_packed_count}, "
        f"Attn(packedQKV)={attn_packed_count}, BiasGelu={bg_count}, "
        f"SkipLN={sln_count + pos_sln_count} (biasAbsorb={sln_bias_count}), "
        f"mhaBiasAbsorb={mha_bias_count}, refBiasFold={folded_ref_biases}, "
        f"dedupCast={dedup_casts} ({len(model.graph.node)} -> {len(nodes6)} nodes)"
    )

    g = helper.make_graph(
        nodes6,
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output),
        initializer=list(inits.values()),
    )
    fused = helper.make_model(
        g,
        producer_name="gnm-tracker-converter",
        opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)],
    )
    fused.ir_version = 10
    return fused


SAMPLES = Path(__file__).resolve().parent.parent / "public" / "samples"
VERIFY_IMAGES = [SAMPLES / "image_01.jpg", SAMPLES / "image_03.jpg"]


def decode_raw_glr(raw_coords: np.ndarray, raw_log_vars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(raw_coords)
    clamped = np.minimum(a, 1.9999999)
    unwarped = np.where(a <= 1.0, raw_coords, np.sign(raw_coords) / (2.0 - clamped))
    coords = (unwarped + 1.0) * 0.5 * 447.0
    variances = np.exp(raw_log_vars) * 50176.0
    return coords, variances


def verify_models(
    tflite_path: Path, onnx_fp32: Path, onnx_fp16: Path, image_paths: list[Path], limits: dict[str, tuple[float, float]]
) -> list[str]:
    """Compare both ONNX models with TFLite and return the accuracy limits that were exceeded."""
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter
    from PIL import Image

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()
    c_idx = next(d["index"] for d in out_dets if d["shape"][-1] == 2)
    v_idx = next(d["index"] for d in out_dets if d["shape"][-1] == 1)

    sess32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(onnx_fp16), providers=["CPUExecutionProvider"])

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
    inv_std = np.array([4.366812229156494, 4.464285373687744, 4.44444465637207], dtype=np.float32).reshape(1, 1, 1, 3)

    failures: list[str] = []
    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        crop = img.crop((left, top, left + side, top + side)).resize((448, 448), Image.BILINEAR)
        arr_u8 = np.asarray(crop, dtype=np.uint8)[None, ...]
        arr_nhwc = (arr_u8.astype(np.float32) / 255.0 - mean) * inv_std

        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], arr_u8)
        interp.invoke()
        t_tfl = (time.perf_counter() - t0) * 1000
        ref_c = interp.get_tensor(c_idx)
        ref_v = interp.get_tensor(v_idx)

        t0 = time.perf_counter()
        rc32, rv32 = sess32.run(None, {"image_nhwc": arr_nhwc})
        c32, v32 = decode_raw_glr(rc32, rv32)
        t_32 = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        rc16, rv16 = sess16.run(None, {"image_nhwc": arr_nhwc})
        c16, v16 = decode_raw_glr(rc16, rv16)
        t_16 = (time.perf_counter() - t0) * 1000

        ref_sig = float(np.median(np.sqrt(np.maximum(ref_v, 0.0)) / 448.0))
        sig32 = float(np.median(np.sqrt(np.maximum(v32, 0.0)) / 448.0))
        sig16 = float(np.median(np.sqrt(np.maximum(v16, 0.0)) / 448.0))

        print(f"\n=== {img_path.name} ===")
        print(f"TFLite ref: {t_tfl:.1f} ms | median_sigma={ref_sig:.5f}")
        for name, ms, sig, coords in (("FP32", t_32, sig32, c32), ("FP16", t_16, sig16, c16)):
            err = np.linalg.norm(coords - ref_c, axis=-1)  # Euclidean, 448x448 pixels
            mean_px, max_px = float(err.mean()), float(err.max())
            print(
                f"ONNX {name} : {ms:.1f} ms | median_sigma={sig:.5f} | "
                f"landmark error max={max_px:.4f} px, mean={mean_px:.5f} px"
            )
            mean_limit, max_limit = limits[name]
            if not (mean_px <= mean_limit and max_px <= max_limit):  # also catches NaN
                failures.append(
                    f"{name} on {img_path.name}: mean {mean_px:.4f} px (limit {mean_limit:g}), "
                    f"max {max_px:.4f} px (limit {max_limit:g})"
                )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert glr_head_small TFLite to FP32 and FP16 ONNX")
    parser.add_argument("--tflite", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, required=True)
    parser.add_argument("--out-fp16", type=Path, required=True)
    parser.add_argument("--verify-images", type=Path, nargs="+", default=VERIFY_IMAGES)
    parser.add_argument("--skip-verify", action="store_true", help="Do not compare with TFLite (not recommended)")
    parser.add_argument("--max-fp32-px", type=float, default=0.05, help="Largest allowed FP32 landmark error")
    parser.add_argument("--max-mean-px", type=float, default=0.5, help="Largest allowed mean FP16 landmark error")
    parser.add_argument("--max-px", type=float, default=2.0, help="Largest allowed single FP16 landmark error")
    args = parser.parse_args()

    # The outputs only replace the existing files once they have passed the check.
    staged: list[tuple[Path, Path]] = []
    try:
        for label, out, fp16 in (("FP32", args.out_fp32, False), ("mixed-precision FP16", args.out_fp16, True)):
            print(f"Converting to ONNX {label}...")
            model = convert_tflite_to_onnx(args.tflite, fp16_backbone=fp16)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".unverified")
            staged.append((tmp, out))
            onnx.save(model, str(tmp))
            print(f"  {tmp.stat().st_size / 1e6:.2f} MB, {len(model.graph.node)} nodes")

        if args.skip_verify:
            print("NOT VERIFIED against TFLite (--skip-verify).")
        else:
            limits = {"FP32": (args.max_fp32_px, args.max_fp32_px), "FP16": (args.max_mean_px, args.max_px)}
            failures = verify_models(args.tflite, staged[0][0], staged[1][0], args.verify_images, limits)
            if failures:
                raise SystemExit("Accuracy check failed, no file was replaced:\n  " + "\n  ".join(failures))
        for tmp, out in staged:
            tmp.replace(out)
            print(f"Saved {out}")
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
