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

    # Graph input is already ImageNet-normalized NCHW float32 [1, 3, 448, 448],
    # feeding directly into Op 4 (first Conv2D) with zero NHWC->NCHW transpose or norm overhead.
    # For FP16 backbone, cast [1, 3, 448, 448] once to FP16 right before Conv 0.
    nchw_cache: dict[str, str] = {}
    nhwc_cache: dict[str, str] = {}
    tensor_is_fp16: set[str] = set()

    if fp16_backbone:
        nodes.append(helper.make_node("Cast", ["image_nchw"], ["image_nchw_f16"], to=TensorProto.FLOAT16))
        tensor_is_fp16.add("image_nchw_f16")
        nchw_cache["t_321"] = "image_nchw_f16"
        tensor_is_fp16.add("t_321")
    else:
        nchw_cache["t_321"] = "image_nchw"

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

    # Ops 562..564 are the final linear coordinate/log-variance heads (kept FP32).
    # Ops 565..576 (Abs/Min/Sign/LessOrEqual/Where/Exp) run in 0.01ms TypeScript on CPU
    # so 100% of the ONNX graph consists of pure GPU-native ops for WebGPU Graph Capture!
    FP32_HEAD_START_OP = 562
    TAIL_STOP_OP = 565

    # Pre-detect ALL 19 LayerNorm blocks in glr_head_small:
    # - Pattern A (10 ops): private centered-variance LayerNorm -> 1 LayerNormalization
    # - Pattern B (13 ops): private E[x^2]-E[x]^2 LayerNorm -> 1 LayerNormalization
    # - Pattern C (10-op shared norm prefix): MUL(x,x), MEAN(x), MEAN(x2), MUL(m,m), SUB_RELU,
    #   RESHAPE, SUB(x,m)->diff, ADD(v,eps), RESHAPE, RSQRT->inv_std, followed anywhere later by
    #   3-op affine blocks: MUL(inv_std, gamma)->t1, MUL(diff, t1)->t2, ADD(t2, beta)->out!
    #   We emit ONE LayerNormalization(x, ones, zeros)->norm_x, and replace each 3-op affine block
    #   with LayerNormalization(x, gamma, beta) — eliminating ALL ReduceMean/Sqrt/Reciprocal ops!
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
    # Map (diff_ti, inv_std_ti) -> (x_ti, eps_val) for shared LayerNorm blocks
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
                        # Shared (diff, inv_std) prefix! Skip the 10-op prefix and fuse ALL 3-op affine consumers!
                        diff_ti = reader.ivec(ops_list[i + 6], 2)[0]
                        inv_std_ti = reader.ivec(ops_list[i + 9], 2)[0]
                        shared_ln_norm[(diff_ti, inv_std_ti)] = (ins0[0], eps_val)
                        for k in range(10):
                            ln_skip.add(i + k)
                        i += 10
                        continue
        i += 1

    # Find every 3-op affine consumer of a shared (diff_ti, inv_std_ti) and fuse into LayerNormalization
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

        if code == 3:  # CONV_2D (emit com.microsoft.FusedConv when activation == Relu)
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
            if act == ACT_RELU:
                nodes.append(
                    helper.make_node(
                        "FusedConv",
                        conv_ins,
                        [conv_out],
                        domain="com.microsoft",
                        kernel_shape=[kh, kw],
                        strides=[sh, sw],
                        dilations=[dh, dw],
                        pads=pads,
                        activation="Relu",
                    )
                )
            else:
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
                if act != ACT_NONE:
                    act_out = next_name("conv_act")
                    apply_fused_act(conv_out, act_out, act, out_fp16)
                    conv_out = act_out
            if out_fp16:
                tensor_is_fp16.add(conv_out)
            to_nhwc(conv_out, out_name, out_fp16)
            continue

        if code == 4:  # DEPTHWISE_CONV_2D (emit com.microsoft.FusedConv when activation == Relu)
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
            if act == ACT_RELU:
                nodes.append(
                    helper.make_node(
                        "FusedConv",
                        conv_ins,
                        [conv_out],
                        domain="com.microsoft",
                        kernel_shape=[kh, kw],
                        strides=[sh, sw],
                        dilations=[dh, dw],
                        pads=pads,
                        group=c_out,
                        activation="Relu",
                    )
                )
            else:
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
                if act != ACT_NONE:
                    act_out = next_name("dw_act")
                    apply_fused_act(conv_out, act_out, act, out_fp16)
                    conv_out = act_out
            if out_fp16:
                tensor_is_fp16.add(conv_out)
            to_nhwc(conv_out, out_name, out_fp16)
            continue

        if code == 9:  # FULLY_CONNECTED -> fused Gemm (MatMul+BiasAdd in 1 GPU shader!)
            x = get_in(ins[0], want_fp16=use_fp16)
            in_shape = reader.tensor_shape(ins[0])
            out_shape = reader.tensor_shape(out_ti)
            has_bias = len(ins) > 2 and ins[2] >= 0
            if has_bias and len(in_shape) == 3 and in_shape[0] == 1:
                m_dim, k_dim = in_shape[1], in_shape[2]
                s_in = add_const(next_name("s2d"), np.array([m_dim, k_dim], dtype=np.int64))
                s_out = add_const(next_name("s3d"), np.array(out_shape, dtype=np.int64))
                x2d = next_name("fc_2d")
                nodes.append(helper.make_node("Reshape", [x, s_in], [x2d]))
                w_arr = const_arrays[ins[1]].copy()  # [Cout, Cin] -> transB=1
                if use_fp16:
                    w_arr = w_arr.astype(np.float16)
                w_name = add_const(next_name(f"w_gemm_{ins[1]}"), w_arr)
                b_name = get_in(ins[2], want_fp16=use_fp16)
                g_out = next_name("gemm_2d")
                nodes.append(helper.make_node("Gemm", [x2d, w_name, b_name], [g_out], transB=1))
                nodes.append(helper.make_node("Reshape", [g_out, s_out], [out_name]))
                if out_fp16:
                    tensor_is_fp16.add(x2d)
                    tensor_is_fp16.add(g_out)
                    tensor_is_fp16.add(out_name)
            else:
                w_arr = np.transpose(const_arrays[ins[1]], (1, 0)).copy()
                if use_fp16:
                    w_arr = w_arr.astype(np.float16)
                w_name = add_const(next_name(f"w_fc_{ins[1]}"), w_arr)
                mm_out = next_name("fc_mm")
                nodes.append(helper.make_node("MatMul", [x, w_name], [mm_out]))
                if out_fp16:
                    tensor_is_fp16.add(mm_out)
                if has_bias:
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

        if code == 40:  # MEAN
            x = get_in(ins[0], want_fp16=use_fp16)
            axes = [int(v) for v in const_arrays[ins[1]].reshape(-1).tolist()]
            keepdims = int(reader.buf[reader.foff(opt, 0)]) if (opt and reader.foff(opt, 0)) else 0
            axes_name = add_const(next_name("axes"), np.array(axes, dtype=np.int64))
            nodes.append(
                helper.make_node("ReduceMean", [x, axes_name], [out_name], keepdims=keepdims)
            )
            if out_fp16:
                tensor_is_fp16.add(out_name)
            continue

        if code == 76:  # RSQRT
            x = get_in(ins[0], want_fp16=use_fp16)
            sq = next_name("sqrt")
            nodes.append(helper.make_node("Sqrt", [x], [sq]))
            nodes.append(helper.make_node("Reciprocal", [sq], [out_name]))
            if out_fp16:
                tensor_is_fp16.add(sq)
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
        "glr_head_small_v4_nchw",
        inputs=[helper.make_tensor_value_info("image_nchw", TensorProto.FLOAT, [1, 3, 448, 448])],
        outputs=[
            helper.make_tensor_value_info("raw_coords", TensorProto.FLOAT, [1, 729, 2]),
            helper.make_tensor_value_info("raw_log_vars", TensorProto.FLOAT, [1, 729, 1]),
        ],
        initializer=used_inits,
    )

    model = helper.make_model(
        graph,
        producer_name="gnm-js-converter",
        opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def decode_raw_glr(raw_coords: np.ndarray, raw_log_vars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(raw_coords)
    clamped = np.minimum(a, 1.9999999)
    unwarped = np.where(a <= 1.0, raw_coords, np.sign(raw_coords) / (2.0 - clamped))
    coords = (unwarped + 1.0) * 0.5 * 447.0
    variances = np.exp(raw_log_vars) * 50176.0
    return coords, variances


def verify_models(tflite_path: Path, onnx_fp32: Path, onnx_fp16: Path, image_paths: list[Path]) -> None:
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

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    inv_std = np.array([4.366812229156494, 4.464285373687744, 4.44444465637207], dtype=np.float32).reshape(1, 3, 1, 1)

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        crop = img.crop((left, top, left + side, top + side)).resize((448, 448), Image.BILINEAR)
        arr_u8 = np.asarray(crop, dtype=np.uint8)[None, ...]
        arr_nchw = (np.transpose(arr_u8.astype(np.float32), (0, 3, 1, 2)) / 255.0 - mean) * inv_std

        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], arr_u8)
        interp.invoke()
        t_tfl = (time.perf_counter() - t0) * 1000
        ref_c = interp.get_tensor(c_idx)
        ref_v = interp.get_tensor(v_idx)

        t0 = time.perf_counter()
        rc32, rv32 = sess32.run(None, {"image_nchw": arr_nchw})
        c32, v32 = decode_raw_glr(rc32, rv32)
        t_32 = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        rc16, rv16 = sess16.run(None, {"image_nchw": arr_nchw})
        c16, v16 = decode_raw_glr(rc16, rv16)
        t_16 = (time.perf_counter() - t0) * 1000

        ref_sig = float(np.median(np.sqrt(np.maximum(ref_v, 0.0)) / 448.0))
        sig32 = float(np.median(np.sqrt(np.maximum(v32, 0.0)) / 448.0))
        sig16 = float(np.median(np.sqrt(np.maximum(v16, 0.0)) / 448.0))

        print(f"\n=== {img_path.name} ===")
        print(f"TFLite ref: {t_tfl:.1f} ms | median_sigma={ref_sig:.5f}")
        print(
            f"ONNX FP32 : {t_32:.1f} ms | median_sigma={sig32:.5f} | "
            f"coord max_err={np.max(np.abs(c32 - ref_c)):.4f} px, mean_err={np.mean(np.abs(c32 - ref_c)):.5f} px"
        )
        print(
            f"ONNX FP16 : {t_16:.1f} ms | median_sigma={sig16:.5f} | "
            f"coord max_err={np.max(np.abs(c16 - ref_c)):.4f} px, mean_err={np.mean(np.abs(c16 - ref_c)):.5f} px"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, required=True)
    parser.add_argument("--out-fp16", type=Path, required=True)
    parser.add_argument("--verify-images", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    print("Converting to ONNX FP32...")
    m32 = convert_tflite_to_onnx(args.tflite, fp16_backbone=False)
    args.out_fp32.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m32, str(args.out_fp32))
    print(f"Saved {args.out_fp32} ({args.out_fp32.stat().st_size / 1e6:.2f} MB, {len(m32.graph.node)} nodes)")

    print("Converting to ONNX mixed-precision FP16 (FP32 decode head)...")
    m16 = convert_tflite_to_onnx(args.tflite, fp16_backbone=True)
    args.out_fp16.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m16, str(args.out_fp16))
    print(f"Saved {args.out_fp16} ({args.out_fp16.stat().st_size / 1e6:.2f} MB, {len(m16.graph.node)} nodes)")

    if args.verify_images:
        verify_models(args.tflite, args.out_fp32, args.out_fp16, args.verify_images)


if __name__ == "__main__":
    main()
