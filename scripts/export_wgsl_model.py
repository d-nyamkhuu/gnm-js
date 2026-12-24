#!/usr/bin/env python3
"""
Exports Google's `glr_head_small_fp16.onnx` (209-node fused graph) into a
zero-dependency static-graph WebGPU bundle:
  - `public/models/glr_wgsl_fp16.bin`  (256-byte aligned FP16/FP32 weight blob, ~16.6 MB)
  - `public/models/glr_wgsl_plan.json` (131 static fused ops + graph-colored buffer slots)

Also executes the exported static plan in NumPy (emulating exact GPU FP16 storage +
FP32 accumulation) and compares its landmarks with `ai-edge-litert`. If the error is above
--max-mean-px or --max-px, nothing is written and the exit status is 1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

ALIGN = 256  # WebGPU minStorageBufferOffsetAlignment


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


class WeightPacker:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0
        self.entries: dict[str, dict[str, Any]] = {}

    def add(self, name: str, arr: np.ndarray) -> dict[str, Any]:
        if name in self.entries:
            return self.entries[name]
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        # Pad storage slice size to multiple of 16 bytes (vec4<f32>) for safe WGSL bindings
        padded_size = align_up(len(raw), 16)
        padded_next = align_up(padded_size, ALIGN)
        entry = {
            "offset": self.offset,
            "size": padded_size,
            "dtype": "f16" if arr_c.dtype == np.float16 else "f32",
            "shape": list(arr_c.shape),
        }
        self.chunks.append(raw + b"\x00" * (padded_next - len(raw)))
        self.offset += padded_next
        self.entries[name] = entry
        return entry

    def finalize(self) -> bytes:
        return b"".join(self.chunks)


def build_plan(onnx_fp32_path: Path, onnx_fp16_path: Path) -> tuple[dict[str, Any], bytes]:
    # Load FP32 ONNX only to get complete inferred shapes for every tensor name
    m32 = onnx.load(str(onnx_fp32_path))
    ms32 = onnx.shape_inference.infer_shapes(m32)
    shapes: dict[str, list[int]] = {}
    for vi in list(ms32.graph.input) + list(ms32.graph.value_info) + list(ms32.graph.output):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for t in m32.graph.initializer:
        shapes[t.name] = list(t.dims)

    m16 = onnx.load(str(onnx_fp16_path))
    inits: dict[str, np.ndarray] = {
        t.name: numpy_helper.to_array(t).copy() for t in m16.graph.initializer
    }
    for k, v in inits.items():
        shapes[k] = list(v.shape)

    nodes = list(m16.graph.node)
    prod: dict[str, tuple[int, onnx.NodeProto]] = {}
    cons: dict[str, list[tuple[int, onnx.NodeProto]]] = {}
    for idx, nd in enumerate(nodes):
        for o in nd.output:
            if o:
                prod[o] = (idx, nd)
        for inp in nd.input:
            if inp:
                cons.setdefault(inp, []).append((idx, nd))

    def get_attr(nd: onnx.NodeProto, name: str, default: Any = None) -> Any:
        for a in nd.attribute:
            if a.name == name:
                if a.type == onnx.AttributeProto.INTS:
                    return list(a.ints)
                if a.type == onnx.AttributeProto.INT:
                    return int(a.i)
                if a.type == onnx.AttributeProto.FLOAT:
                    return float(a.f)
                if a.type == onnx.AttributeProto.STRING:
                    return a.s.decode()
        return default

    packer = WeightPacker()
    ops: list[dict[str, Any]] = []
    # Maps logical tensor name -> (dtype, shape, is_nhwc)
    tensor_info: dict[str, dict[str, Any]] = {}
    consumed_nodes: set[int] = set()

    # Track aliases so skipped Cast/Transpose/Reshape point directly to the NHWC tensor
    alias: dict[str, str] = {}

    def resolve(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    def register_tensor(name: str, dtype: str, shape: list[int]) -> None:
        tensor_info[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "bytes": align_up(int(np.prod(shape)) * (2 if dtype == "f16" else 4), 16),
        }

    # Special external input buffer: RGBA8 [448, 448, 4] uint8 (u32 per pixel)
    register_tensor("rgba_in", "u32", [448, 448])

    # Pre-check Conv+Relu and Conv+Add patterns in the stem
    # Also pack shared-input K/V MatMuls feeding MultiHeadAttention into a single KV GEMM!
    mha_kv_packed: dict[int, tuple[int, int, str, str, str, str]] = {}
    for idx, nd in enumerate(nodes):
        if nd.op_type == "MultiHeadAttention":
            q_in, k_in, v_in = nd.input[0], nd.input[1], nd.input[2]
            if k_in in prod and v_in in prod:
                ki, kn = prod[k_in]
                vi, vn = prod[v_in]
                if (
                    kn.op_type == "MatMul"
                    and vn.op_type == "MatMul"
                    and kn.input[0] == vn.input[0]
                    and len(cons.get(k_in, [])) == 1
                    and len(cons.get(v_in, [])) == 1
                ):
                    mha_kv_packed[idx] = (ki, vi, kn.input[0], kn.input[1], vn.input[1], f"kv_{idx}")

    # Track the 4 iterative coord heads so heads 2..4 accumulate directly into raw_coords (f32)
    coord_accum_names = {"fc_mm_363", "fc_mm_396", "fc_mm_429", "t_878", "t_759", "t_819"}
    coord_head_idx = 0

    i = 0
    while i < len(nodes):
        if i in consumed_nodes:
            i += 1
            continue
        nd = nodes[i]

        # [0] Cast(image_nhwc) & [1] Transpose(NHWC->NCHW) -> bypassed directly by fused RGBA Layer 0
        if i in (0, 1):
            alias[nd.output[0]] = "rgba_in"
            i += 1
            continue

        # Conv layers (49 total: 1 RGBA stem 3x3 s2, 16 DW 3x3, 32 PW 1x1)
        if nd.op_type == "Conv":
            x_name = resolve(nd.input[0])
            w_arr = inits[nd.input[1]]  # ONNX [Cout, Cin/g, kh, kw] f16
            b_arr = inits[nd.input[2]]  # [Cout] f16
            group = get_attr(nd, "group", 1)
            strides = get_attr(nd, "strides", [1, 1])
            pads = get_attr(nd, "pads", [0, 0, 0, 0])
            ks = get_attr(nd, "kernel_shape", [1, 1])
            out_nchw_shape = shapes[nd.output[0]]  # [1, Cout, Hout, Wout]
            _, c_out, h_out, w_out = out_nchw_shape

            # Fuse immediate Relu or residual Add!
            out_name = nd.output[0]
            act = 0  # 0=none, 1=relu, 2=gelu
            skip_name: str | None = None
            c_list = cons.get(out_name, [])
            if len(c_list) == 1:
                cidx, cnd = c_list[0]
                if cnd.op_type == "Relu":
                    act = 1
                    consumed_nodes.add(cidx)
                    out_name = cnd.output[0]
                elif cnd.op_type == "Add" and cnd.input[0] not in inits and cnd.input[1] not in inits:
                    other = cnd.input[1] if cnd.input[0] == out_name else cnd.input[0]
                    skip_name = resolve(other)
                    consumed_nodes.add(cidx)
                    out_name = cnd.output[0]

            # Layer 0: fused RGBA8 -> ImageNet norm -> Conv3x3 s2 + Bias + ReLU
            if x_name == "rgba_in":
                assert ks == [3, 3] and strides == [2, 2] and group == 1 and act == 1
                # Pack weights [Cout=32, kh=3, kw=3, 4] f16 (channel 3 zero-padded)
                w_pad = np.zeros((c_out, 3, 3, 4), dtype=np.float16)
                w_pad[:, :, :, :3] = np.transpose(w_arr, (0, 2, 3, 1))
                w_ref = packer.add(f"w_rgba_{i}", w_pad)
                b_ref = packer.add(f"b_rgba_{i}", b_arr.astype(np.float16))
                register_tensor(out_name, "f16", [h_out, w_out, c_out])
                ops.append({
                    "op": "rgba_conv3x3_s2_relu",
                    "in": "rgba_in",
                    "out": out_name,
                    "w": w_ref,
                    "b": b_ref,
                    "inH": 448,
                    "inW": 448,
                    "outH": h_out,
                    "outW": w_out,
                    "cOut": c_out,
                    "padTop": pads[0],
                    "padLeft": pads[1],
                })
                i += 1
                continue

            in_shape = tensor_info[x_name]["shape"]  # [Hin, Win, Cin]
            h_in, w_in, c_in = in_shape

            # Depthwise 3x3 Conv (NHWC vec4<f16>)
            if group > 1:
                assert group == c_in == c_out and ks == [3, 3] and skip_name is None
                # Transpose [C, 1, 3, 3] -> [9, C] for 100% coalesced channel loads
                w_dw = np.transpose(w_arr[:, 0, :, :].reshape(c_out, 9), (1, 0)).astype(np.float16)
                w_ref = packer.add(f"w_dw_{i}", w_dw)
                b_ref = packer.add(f"b_dw_{i}", b_arr.astype(np.float16))
                register_tensor(out_name, "f16", [h_out, w_out, c_out])
                ops.append({
                    "op": "dwconv3x3",
                    "in": x_name,
                    "out": out_name,
                    "w": w_ref,
                    "b": b_ref,
                    "inH": h_in,
                    "inW": w_in,
                    "outH": h_out,
                    "outW": w_out,
                    "C": c_out,
                    "stride": strides[0],
                    "padTop": pads[0],
                    "padLeft": pads[1],
                    "act": act,
                })
                i += 1
                continue

            # Pointwise 1x1 Conv == pure GEMM [H*W, Cin] @ [Cin, Cout] + Bias + Act/Skip!
            assert ks == [1, 1] and strides == [1, 1] and pads == [0, 0, 0, 0]
            # w_arr is [Cout, Cin, 1, 1] -> transpose to [Cin, Cout]
            w_pw = np.transpose(w_arr.reshape(c_out, c_in), (1, 0)).astype(np.float16)
            w_ref = packer.add(f"w_pw_{i}", w_pw)
            b_ref = packer.add(f"b_pw_{i}", b_arr.astype(np.float16))
            register_tensor(out_name, "f16", [h_out, w_out, c_out])
            ops.append({
                "op": "gemm_f16",
                "in": x_name,
                "out": out_name,
                "w": w_ref,
                "b": b_ref,
                "skip": skip_name,
                "M": h_out * w_out,
                "K": c_in,
                "N": c_out,
                "act": act,
            })
            i += 1
            continue

        # Nodes [96..106]: Conv stem [28,28,256] -> separable spatial projection [10,10,256] = [100,256]
        if i == 96 and nd.op_type == "Transpose":
            src_28 = resolve(nd.input[0])  # [28, 28, 256]
            assert tensor_info[src_28]["shape"] == [28, 28, 256]
            proj_w = inits["c_383_f16"].astype(np.float16)  # [28, 10]
            assert list(proj_w.shape) == [28, 10]
            p_ref = packer.add("w_spatial_28_10", proj_w)
            tmp_name = "spatial_10x28"
            out_name = nodes[106].output[0]  # t_390 [1, 100, 256]
            register_tensor(tmp_name, "f16", [10, 28, 256])
            register_tensor(out_name, "f16", [100, 256])
            ops.append({
                "op": "spatial_pool_h",
                "in": src_28,
                "out": tmp_name,
                "w": p_ref,
                "inH": 28,
                "inW": 28,
                "outH": 10,
                "C": 256,
            })
            ops.append({
                "op": "spatial_pool_w",
                "in": tmp_name,
                "out": out_name,
                "w": p_ref,
                "outH": 10,
                "inW": 28,
                "outW": 10,
                "C": 256,
            })
            for k_skip in range(96, 107):
                consumed_nodes.add(k_skip)
            i = 107
            continue

        # LayerNormalization
        if nd.op_type == "LayerNormalization":
            x_name = resolve(nd.input[0])
            sh = tensor_info[x_name]["shape"]
            rows = int(np.prod(sh[:-1]))
            dim = sh[-1]
            assert dim == 256
            g_ref = packer.add(f"ln_g_{i}", inits[nd.input[1]].astype(np.float16))
            b_ref = packer.add(f"ln_b_{i}", inits[nd.input[2]].astype(np.float16))
            eps = get_attr(nd, "epsilon", 1e-6)
            out_name = nd.output[0]
            register_tensor(out_name, "f16", [rows, dim])
            ops.append({
                "op": "layernorm_f16",
                "in": x_name,
                "skip": None,
                "skipConst": None,
                "bias": None,
                "gamma": g_ref,
                "beta": b_ref,
                "out": out_name,
                "sumOut": None,
                "rows": rows,
                "dim": dim,
                "eps": eps,
            })
            i += 1
            continue

        # SkipLayerNormalization (inputs: [in0, in1, gamma, beta, optional bias])
        if nd.op_type == "SkipLayerNormalization":
            in0_raw, in1_raw = nd.input[0], nd.input[1]
            # One of in0/in1 might be a constant 3D pos_embed (c_237_f16 / c_236_f16)
            if in1_raw in inits:
                x_name = resolve(in0_raw)
                skip_name = None
                skip_const = packer.add(f"sln_pos_{i}", inits[in1_raw].reshape(-1, 256).astype(np.float16))
            elif in0_raw in inits:
                x_name = resolve(in1_raw)
                skip_name = None
                skip_const = packer.add(f"sln_pos_{i}", inits[in0_raw].reshape(-1, 256).astype(np.float16))
            else:
                x_name = resolve(in0_raw)
                skip_name = resolve(in1_raw)
                skip_const = None

            sh = tensor_info[x_name]["shape"]
            rows = int(np.prod(sh[:-1]))
            dim = sh[-1]
            assert dim == 256
            g_ref = packer.add(f"sln_g_{i}", inits[nd.input[2]].astype(np.float16))
            b_ref = packer.add(f"sln_b_{i}", inits[nd.input[3]].astype(np.float16))
            bias_ref = (
                packer.add(f"sln_bias_{i}", inits[nd.input[4]].astype(np.float16))
                if len(nd.input) >= 5 and nd.input[4]
                else None
            )
            eps = get_attr(nd, "epsilon", 1e-6)
            out_name = nd.output[0]
            sum_out = nd.output[3] if len(nd.output) >= 4 and nd.output[3] else None
            register_tensor(out_name, "f16", [rows, dim])
            if sum_out:
                register_tensor(sum_out, "f16", [rows, dim])
            ops.append({
                "op": "layernorm_f16",
                "in": x_name,
                "skip": skip_name,
                "skipConst": skip_const,
                "bias": bias_ref,
                "gamma": g_ref,
                "beta": b_ref,
                "out": out_name,
                "sumOut": sum_out,
                "rows": rows,
                "dim": dim,
                "eps": eps,
            })
            i += 1
            continue

        # Self-attention packed QKV `com.microsoft.Attention` -> 1 QKV GEMM + 1 MHA dispatch!
        if nd.op_type == "Attention":
            x_name = resolve(nd.input[0])
            w_qkv = inits[nd.input[1]].astype(np.float16)  # [256, q+k+v]
            b_qkv = inits[nd.input[2]].astype(np.float16)  # [q+k+v]
            num_heads = get_attr(nd, "num_heads", 4)
            qkv_sizes = get_attr(nd, "qkv_hidden_sizes")
            rows, k_dim = tensor_info[x_name]["shape"]
            total_n = w_qkv.shape[1]
            if qkv_sizes:
                q_dim, k_hdim, v_dim = qkv_sizes
            else:
                q_dim = k_hdim = v_dim = total_n // 3

            qkv_tmp = f"qkv_act_{i}"
            register_tensor(qkv_tmp, "f16", [rows, total_n])
            w_ref = packer.add(f"w_attn_qkv_{i}", w_qkv)
            b_ref = packer.add(f"b_attn_qkv_{i}", b_qkv)
            ops.append({
                "op": "gemm_f16",
                "in": x_name,
                "out": qkv_tmp,
                "w": w_ref,
                "b": b_ref,
                "skip": None,
                "M": rows,
                "K": k_dim,
                "N": total_n,
                "act": 0,
            })
            out_name = nd.output[0]
            register_tensor(out_name, "f16", [rows, v_dim])
            ops.append({
                "op": "mha_f16",
                "q": qkv_tmp,
                "qConst": None,
                "k": qkv_tmp,
                "v": qkv_tmp,
                "bias": None,  # already fused into QKV GEMM!
                "out": out_name,
                "Sq": rows,
                "Sk": rows,
                "numHeads": num_heads,
                "qkHeadDim": q_dim // num_heads,
                "vHeadDim": v_dim // num_heads,
                "qStride": total_n,
                "qOffset": 0,
                "kStride": total_n,
                "kOffset": q_dim,
                "vStride": total_n,
                "vOffset": q_dim + k_hdim,
            })
            i += 1
            continue

        # Cross-attention `com.microsoft.MultiHeadAttention`
        if nd.op_type == "MultiHeadAttention":
            q_raw, k_raw, v_raw, bias_raw = nd.input[0], nd.input[1], nd.input[2], nd.input[3]
            num_heads = get_attr(nd, "num_heads", 4)
            b_arr = inits[bias_raw].astype(np.float16)  # [768]
            out_name = nd.output[0]

            if q_raw in inits:
                q_arr = inits[q_raw].reshape(-1, 256).astype(np.float16)
                sq = q_arr.shape[0]
                q_name = None
                q_const = packer.add(f"mha_qconst_{i}", q_arr)
            else:
                q_name = resolve(q_raw)
                q_const = None
                sq = tensor_info[q_name]["shape"][0]

            if i in mha_kv_packed:
                _, _, _, _, _, kv_tmp = mha_kv_packed[i]
                sk = tensor_info[kv_tmp]["shape"][0]
                # K and V already had their biases fused into the packed KV GEMM!
                # Only Q bias (if Q is not const) needs adding -> actually fuse Q bias into Q's GEMM too!
                b_ref = packer.add(f"mha_bias_{i}", b_arr)
                register_tensor(out_name, "f16", [sq, 256])
                ops.append({
                    "op": "mha_f16",
                    "q": q_name,
                    "qConst": q_const,
                    "k": kv_tmp,
                    "v": kv_tmp,
                    "bias": b_ref if q_name is not None else None,
                    "out": out_name,
                    "Sq": sq,
                    "Sk": sk,
                    "numHeads": num_heads,
                    "qkHeadDim": 64,
                    "vHeadDim": 64,
                    "qStride": 256,
                    "qOffset": 0,
                    "kStride": 512,
                    "kOffset": 0,
                    "vStride": 512,
                    "vOffset": 256,
                    "biasQOnly": True,
                })
            else:
                raise RuntimeError(f"Expected packed KV for MHA node {i}")
            i += 1
            continue

        # Check if this MatMul is the first half of a packed KV pair for an upcoming MHA
        kv_match = None
        for mha_idx, info in mha_kv_packed.items():
            if info[0] == i or info[1] == i:
                kv_match = (mha_idx, info)
                break
        if kv_match is not None:
            mha_idx, (ki, vi, x_raw, wk_name, wv_name, kv_tmp) = kv_match
            consumed_nodes.add(ki)
            consumed_nodes.add(vi)
            x_name = resolve(x_raw)
            rows, k_dim = tensor_info[x_name]["shape"]
            wk = inits[wk_name].astype(np.float16)  # [256, 256]
            wv = inits[wv_name].astype(np.float16)  # [256, 256]
            w_kv = np.concatenate([wk, wv], axis=1)  # [256, 512]
            # Extract K & V biases from the MHA's qkv_bias [768] so KV GEMM fuses them directly!
            mha_bias = inits[nodes[mha_idx].input[3]].astype(np.float16)
            b_kv = mha_bias[256:768].copy()
            register_tensor(kv_tmp, "f16", [rows, 512])
            ops.append({
                "op": "gemm_f16",
                "in": x_name,
                "out": kv_tmp,
                "w": packer.add(f"w_kv_{mha_idx}", w_kv),
                "b": packer.add(f"b_kv_{mha_idx}", b_kv),
                "skip": None,
                "M": rows,
                "K": k_dim,
                "N": 512,
                "act": 0,
            })
            i += 1
            continue

        # Cast nodes at decoder tail -> bypass (our head_gemm_f32 reads f16 activations and outputs f32 directly!)
        if nd.op_type == "Cast":
            alias[nd.output[0]] = resolve(nd.input[0])
            i += 1
            continue

        # Concat [2, 256] + [100, 256] -> [102, 256]
        if nd.op_type == "Concat":
            a_name = resolve(nd.input[0])
            b_name = resolve(nd.input[1])
            ra, ca = tensor_info[a_name]["shape"]
            rb, cb = tensor_info[b_name]["shape"]
            assert ca == cb == 256
            out_name = nd.output[0]
            register_tensor(out_name, "f16", [ra + rb, 256])
            ops.append({
                "op": "concat_rows_f16",
                "a": a_name,
                "b": b_name,
                "out": out_name,
                "rowsA": ra,
                "rowsB": rb,
                "dim": 256,
            })
            i += 1
            continue

        # Remaining MatMul ops (Transformer FFN, Attn Out Proj, and Decode Heads)
        if nd.op_type == "MatMul":
            x_name = resolve(nd.input[0])
            w_arr = inits[nd.input[1]]
            k_dim, n_dim = w_arr.shape
            rows = tensor_info[x_name]["shape"][0]
            out_name = nd.output[0]

            # Final coordinate & log_var decode heads (N == 2 or N == 1) -> exact FP32 accumulation!
            if n_dim in (1, 2):
                b_arr = np.zeros((n_dim,), dtype=np.float32)
                c_list = cons.get(out_name, [])
                if len(c_list) == 1 and c_list[0][1].op_type == "Add":
                    cidx, cnd = c_list[0]
                    if cnd.input[1] in inits:
                        b_arr = inits[cnd.input[1]].astype(np.float32)
                        consumed_nodes.add(cidx)
                        out_name = cnd.output[0]
                if n_dim == 2:
                    # 4 iterative coordinate heads -> accumulate directly into `raw_coords` (f32 [729, 2])!
                    is_first = coord_head_idx == 0
                    coord_head_idx += 1
                    if is_first:
                        register_tensor("raw_coords", "f32", [rows, 2])
                    ops.append({
                        "op": "head_gemm_f32",
                        "in": x_name,
                        "out": "raw_coords",
                        "w": packer.add(f"w_head_c_{i}", w_arr.astype(np.float32)),
                        "b": packer.add(f"b_head_c_{i}", b_arr.astype(np.float32)),
                        "M": rows,
                        "K": k_dim,
                        "N": 2,
                        "accum": not is_first,
                    })
                    alias[out_name] = "raw_coords"
                else:
                    register_tensor("raw_log_vars", "f32", [rows, 1])
                    ops.append({
                        "op": "head_gemm_f32",
                        "in": x_name,
                        "out": "raw_log_vars",
                        "w": packer.add(f"w_head_v_{i}", w_arr.astype(np.float32)),
                        "b": packer.add(f"b_head_v_{i}", b_arr.astype(np.float32)),
                        "M": rows,
                        "K": k_dim,
                        "N": 1,
                        "accum": False,
                    })
                i += 1
                continue

            # Standard FP16 Transformer GEMM: check for fused BiasGelu or Add(bias)+Add(skip)
            b_ref = None
            skip_name = None
            act = 0
            c_list = cons.get(out_name, [])
            if len(c_list) == 1:
                cidx, cnd = c_list[0]
                if cnd.op_type == "BiasGelu":
                    act = 2
                    b_ref = packer.add(f"b_mm_{i}", inits[cnd.input[1]].astype(np.float16))
                    consumed_nodes.add(cidx)
                    out_name = cnd.output[0]
                elif cnd.op_type == "Add" and cnd.input[1] in inits:
                    b_ref = packer.add(f"b_mm_{i}", inits[cnd.input[1]].astype(np.float16))
                    consumed_nodes.add(cidx)
                    out_name = cnd.output[0]
                    # Check if immediately followed by residual Add(skip, out_name)
                    c2 = cons.get(out_name, [])
                    if len(c2) == 1 and c2[0][1].op_type == "Add":
                        c2idx, c2nd = c2[0]
                        if c2nd.input[0] not in inits and c2nd.input[1] not in inits:
                            other = c2nd.input[1] if c2nd.input[0] == out_name else c2nd.input[0]
                            skip_name = resolve(other)
                            consumed_nodes.add(c2idx)
                            out_name = c2nd.output[0]

            register_tensor(out_name, "f16", [rows, n_dim])
            ops.append({
                "op": "gemm_f16",
                "in": x_name,
                "out": out_name,
                "w": packer.add(f"w_mm_{i}", w_arr.astype(np.float16)),
                "b": b_ref,
                "skip": skip_name,
                "M": rows,
                "K": k_dim,
                "N": n_dim,
                "act": act,
            })
            i += 1
            continue

        # Skip the intermediate coord-head Add nodes (already accumulated in-place by head_gemm_f32!)
        if nd.op_type == "Add" and (resolve(nd.input[0]) == "raw_coords" and resolve(nd.input[1]) == "raw_coords"):
            alias[nd.output[0]] = "raw_coords"
            i += 1
            continue

        raise RuntimeError(f"Unhandled node [{i}] {nd.op_type} in={list(nd.input)} out={list(nd.output)}")

    # === Static Liveness Graph Coloring -> Minimal Distinct GPUBuffer Slots ===
    # Dedicated external/output slots:
    #   "rgba_in"      -> dedicated input GPUBuffer
    #   "raw_coords"   -> dedicated f32 output GPUBuffer (readback)
    #   "raw_log_vars" -> dedicated f32 output GPUBuffer (readback)
    special_tensors = {"rgba_in", "raw_coords", "raw_log_vars"}

    def op_reads(op: dict[str, Any]) -> list[str]:
        res = []
        for k in ("in", "skip", "q", "k", "v", "a", "b"):
            val = op.get(k)
            if isinstance(val, str) and val not in special_tensors and val in tensor_info:
                res.append(val)
        return res

    def op_writes(op: dict[str, Any]) -> list[str]:
        res = []
        for k in ("out", "sumOut"):
            val = op.get(k)
            if isinstance(val, str) and val not in special_tensors and val in tensor_info:
                res.append(val)
        return res

    first_def: dict[str, int] = {}
    last_use: dict[str, int] = {}
    for step, op in enumerate(ops):
        for t in op_writes(op):
            if t not in first_def:
                first_def[t] = step
            last_use[t] = max(last_use.get(t, step), step)
        for t in op_reads(op):
            last_use[t] = max(last_use.get(t, step), step)

    # Sort tensors by descending byte size for tight slot packing (greedy interval coloring)
    act_tensors = sorted(first_def.keys(), key=lambda t: (-tensor_info[t]["bytes"], first_def[t]))
    slots: list[dict[str, Any]] = []  # each: {"bytes": int, "intervals": [(start, end)]}
    tensor_to_slot: dict[str, int] = {}

    for t in act_tensors:
        s0, s1 = first_def[t], last_use[t]
        t_bytes = tensor_info[t]["bytes"]
        # Pick the smallest-fitting existing slot with no overlapping [s0, s1] interval!
        # Note: intervals overlap if a0 <= b1 and b0 <= a1 (inclusive, so reader & writer of same op NEVER share a slot!)
        best_slot = None
        best_waste = None
        for si, sl in enumerate(slots):
            conflict = any(s0 <= e1 and e0 <= s1 for (e0, e1) in sl["intervals"])
            if not conflict:
                waste = abs(sl["bytes"] - t_bytes)
                if best_slot is None or waste < best_waste:
                    best_slot = si
                    best_waste = waste
        if best_slot is None:
            best_slot = len(slots)
            slots.append({"bytes": t_bytes, "intervals": [(s0, s1)]})
        else:
            slots[best_slot]["bytes"] = max(slots[best_slot]["bytes"], t_bytes)
            slots[best_slot]["intervals"].append((s0, s1))
        tensor_to_slot[t] = best_slot

    # Sanity check: NO op reads and writes the same GPUBuffer slot!
    for step, op in enumerate(ops):
        r_slots = {tensor_to_slot[t] for t in op_reads(op)}
        w_slots = {tensor_to_slot[t] for t in op_writes(op)}
        assert r_slots.isdisjoint(w_slots), f"Slot hazard at op {step} {op['op']}: {r_slots} & {w_slots}"

    # Attach slot IDs to tensor references inside ops
    def slot_id(tname: str | None) -> int | str | None:
        if tname is None:
            return None
        if tname in special_tensors:
            return tname
        return tensor_to_slot[tname]

    compiled_ops = []
    for op in ops:
        cop = dict(op)
        for k in ("in", "skip", "q", "k", "v", "a", "b", "out", "sumOut"):
            if k in cop and isinstance(cop[k], str):
                cop[k] = slot_id(cop[k])
        compiled_ops.append(cop)

    weights_bytes = packer.finalize()
    slot_sizes = [sl["bytes"] for sl in slots]
    plan = {
        "version": 1,
        "inputSize": 448,
        "numLandmarks": 729,
        "weightsBytes": len(weights_bytes),
        "activationSlots": slot_sizes,
        "ops": compiled_ops,
    }
    print(
        f"Exported WGSL static plan: {len(compiled_ops)} dispatches, "
        f"{len(slot_sizes)} activation GPUBuffers ({sum(slot_sizes)/1e6:.2f} MB total), "
        f"weights={len(weights_bytes)/1e6:.2f} MB"
    )
    print(f"  Activation slot sizes (MB): {[round(s/1e6, 2) for s in slot_sizes]}")
    return plan, weights_bytes


SAMPLES = Path(__file__).resolve().parent.parent / "public" / "samples"
VERIFY_IMAGES = [SAMPLES / "image_01.jpg", SAMPLES / "image_03.jpg"]


def verify_plan_numpy(
    plan: dict[str, Any], weights_bytes: bytes, tflite_path: Path, image_paths: list[Path]
) -> tuple[float, float]:
    """Returns the worst (mean, max) Euclidean landmark error in 448x448 pixels over the images."""
    from ai_edge_litert.interpreter import Interpreter
    from PIL import Image

    def read_w(ref: dict[str, Any]) -> np.ndarray:
        dt = np.float16 if ref["dtype"] == "f16" else np.float32
        n = int(np.prod(ref["shape"]))
        arr = np.frombuffer(weights_bytes, dtype=dt, count=n, offset=ref["offset"])
        return arr.reshape(ref["shape"])

    def gelu_tanh(x: np.ndarray) -> np.ndarray:
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))

    def run_plan(rgba_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slots: dict[int | str, np.ndarray] = {}
        slots["rgba_in"] = rgba_u8
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        inv_std = np.array([4.3668122, 4.4642854, 4.4444447], dtype=np.float32)

        for op in plan["ops"]:
            kind = op["op"]
            if kind == "rgba_conv3x3_s2_relu":
                rgb = (rgba_u8[:, :, :3].astype(np.float32) / 255.0 - mean) * inv_std
                # pad [0, 0, 1, 1]
                padded = np.pad(rgb, ((0, 1), (0, 1), (0, 0)))
                w = read_w(op["w"])[:, :, :, :3].astype(np.float32)  # [32, 3, 3, 3]
                b = read_w(op["b"]).astype(np.float32)
                out = np.zeros((224, 224, 32), dtype=np.float32)
                for ky in range(3):
                    for kx in range(3):
                        patch = padded[ky : ky + 448 : 2, kx : kx + 448 : 2, :]  # [224, 224, 3]
                        out += np.tensordot(patch, w[:, ky, kx, :], axes=([-1], [-1]))
                out = np.maximum(0.0, out + b)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "dwconv3x3":
                x = slots[op["in"]].reshape(op["inH"], op["inW"], op["C"]).astype(np.float32)
                w = read_w(op["w"]).astype(np.float32)  # [9, C]
                b = read_w(op["b"]).astype(np.float32)
                s = op["stride"]
                pt, pl = op["padTop"], op["padLeft"]
                pb = max(0, (op["outH"] - 1) * s + 3 - op["inH"] - pt)
                pr = max(0, (op["outW"] - 1) * s + 3 - op["inW"] - pl)
                padded = np.pad(x, ((pt, pb), (pl, pr), (0, 0)))
                out = np.zeros((op["outH"], op["outW"], op["C"]), dtype=np.float32)
                for ky in range(3):
                    for kx in range(3):
                        patch = padded[ky : ky + op["outH"] * s : s, kx : kx + op["outW"] * s : s, :]
                        out += patch * w[ky * 3 + kx]
                out += b
                if op["act"] == 1:
                    out = np.maximum(0.0, out)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "gemm_f16":
                x = slots[op["in"]].reshape(op["M"], op["K"]).astype(np.float32)
                w = read_w(op["w"]).astype(np.float32)
                out = x @ w
                if op["b"] is not None:
                    out += read_w(op["b"]).astype(np.float32)
                if op["skip"] is not None:
                    out += slots[op["skip"]].reshape(op["M"], op["N"]).astype(np.float32)
                if op["act"] == 1:
                    out = np.maximum(0.0, out)
                elif op["act"] == 2:
                    out = gelu_tanh(out)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "spatial_pool_h":
                x = slots[op["in"]].reshape(28, 28, 256).astype(np.float32)
                p = read_w(op["w"]).astype(np.float32)  # [28, 10]
                out = np.einsum("hwc,ho->owc", x, p)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "spatial_pool_w":
                x = slots[op["in"]].reshape(10, 28, 256).astype(np.float32)
                p = read_w(op["w"]).astype(np.float32)  # [28, 10]
                out = np.einsum("owc,wk->okc", x, p).reshape(100, 256)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "layernorm_f16":
                v = slots[op["in"]].reshape(op["rows"], op["dim"]).astype(np.float32).copy()
                if op["skip"] is not None:
                    v += slots[op["skip"]].reshape(op["rows"], op["dim"]).astype(np.float32)
                if op["skipConst"] is not None:
                    v += read_w(op["skipConst"]).reshape(op["rows"], op["dim"]).astype(np.float32)
                if op["bias"] is not None:
                    v += read_w(op["bias"]).astype(np.float32)
                if op["sumOut"] is not None:
                    slots[op["sumOut"]] = v.astype(np.float16)
                mean_v = np.mean(v, axis=-1, keepdims=True)
                var_v = np.mean((v - mean_v) ** 2, axis=-1, keepdims=True)
                norm = (v - mean_v) / np.sqrt(var_v + op["eps"])
                out = norm * read_w(op["gamma"]).astype(np.float32) + read_w(op["beta"]).astype(np.float32)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "mha_f16":
                sq, sk = op["Sq"], op["Sk"]
                nh, qkd, vd = op["numHeads"], op["qkHeadDim"], op["vHeadDim"]
                if op["qConst"] is not None:
                    q_full = read_w(op["qConst"]).reshape(sq, op["qStride"]).astype(np.float32)
                else:
                    q_full = slots[op["q"]].reshape(sq, op["qStride"]).astype(np.float32)
                k_full = slots[op["k"]].reshape(sk, op["kStride"]).astype(np.float32)
                v_full = slots[op["v"]].reshape(sk, op["vStride"]).astype(np.float32)
                q = q_full[:, op["qOffset"] : op["qOffset"] + nh * qkd].copy()
                k = k_full[:, op["kOffset"] : op["kOffset"] + nh * qkd].copy()
                v = v_full[:, op["vOffset"] : op["vOffset"] + nh * vd].copy()
                if op["bias"] is not None:
                    b = read_w(op["bias"]).astype(np.float32)
                    q += b[: nh * qkd]
                    if not op.get("biasQOnly", False):
                        k += b[nh * qkd : 2 * nh * qkd]
                        v += b[2 * nh * qkd :]
                q = q.reshape(sq, nh, qkd)
                k = k.reshape(sk, nh, qkd)
                v = v.reshape(sk, nh, vd)
                # [nh, sq, sk]
                scores = np.einsum("qhd,khd->hqk", q, k)
                scores -= np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                out = np.einsum("hqk,khd->qhd", probs, v).reshape(sq, nh * vd)
                slots[op["out"]] = out.astype(np.float16)

            elif kind == "concat_rows_f16":
                a = slots[op["a"]].reshape(op["rowsA"], op["dim"])
                b = slots[op["b"]].reshape(op["rowsB"], op["dim"])
                slots[op["out"]] = np.concatenate([a, b], axis=0).astype(np.float16)

            elif kind == "head_gemm_f32":
                x = slots[op["in"]].reshape(op["M"], op["K"]).astype(np.float32)
                w = read_w(op["w"]).astype(np.float32)
                b = read_w(op["b"]).astype(np.float32)
                res = x @ w + b
                if op["accum"]:
                    slots[op["out"]] = slots[op["out"]] + res
                else:
                    slots[op["out"]] = res

        return slots["raw_coords"], slots["raw_log_vars"]

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()
    c_idx = next(d["index"] for d in out_dets if d["shape"][-1] == 2)
    v_idx = next(d["index"] for d in out_dets if d["shape"][-1] == 1)

    worst_mean = worst_max = 0.0
    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        crop = img.crop((left, top, left + side, top + side)).resize((448, 448), Image.BILINEAR)
        arr_rgb = np.asarray(crop, dtype=np.uint8)
        arr_rgba = np.concatenate([arr_rgb, np.full((448, 448, 1), 255, dtype=np.uint8)], axis=-1)

        interp.set_tensor(in_det["index"], arr_rgb[None, ...])
        interp.invoke()
        ref_c = interp.get_tensor(c_idx)[0]
        ref_v = interp.get_tensor(v_idx)[0]

        rc, rv = run_plan(arr_rgba)
        a = np.abs(rc)
        unwarp = np.where(a <= 1.0, rc, np.sign(rc) / (2.0 - np.minimum(a, 1.9999999)))
        coords = (unwarp + 1.0) * 0.5 * 447.0
        variances = np.exp(rv) * 50176.0

        ref_sig = float(np.median(np.sqrt(np.maximum(ref_v, 0.0)) / 448.0))
        sig = float(np.median(np.sqrt(np.maximum(variances, 0.0)) / 448.0))
        err = np.linalg.norm(coords - ref_c, axis=-1)
        # np.maximum keeps NaN, which then fails the limit check
        worst_mean = float(np.maximum(worst_mean, err.mean()))
        worst_max = float(np.maximum(worst_max, err.max()))
        print(
            f"  [{img_path.name}] WGSL-Plan NumPy ref vs TFLite: "
            f"sigma={sig:.5f} (ref={ref_sig:.5f}) | "
            f"landmark error max={err.max():.4f} px, mean={err.mean():.5f} px"
        )
    return worst_mean, worst_max


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the static WGSL plan and weights of glr_head_small")
    parser.add_argument("--onnx-fp32", type=Path, required=True)
    parser.add_argument("--onnx-fp16", type=Path, required=True)
    parser.add_argument("--tflite", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("public/models"))
    parser.add_argument("--verify-images", type=Path, nargs="+", default=VERIFY_IMAGES)
    parser.add_argument("--skip-verify", action="store_true", help="Do not compare with TFLite (not recommended)")
    parser.add_argument("--max-mean-px", type=float, default=0.5, help="Largest allowed mean landmark error")
    parser.add_argument("--max-px", type=float, default=2.0, help="Largest allowed single landmark error")
    args = parser.parse_args()

    plan, weights_bytes = build_plan(args.onnx_fp32, args.onnx_fp16)
    if args.skip_verify:
        print("NOT VERIFIED against TFLite (--skip-verify).")
    else:
        mean_px, max_px = verify_plan_numpy(plan, weights_bytes, args.tflite, args.verify_images)
        if not (mean_px <= args.max_mean_px and max_px <= args.max_px):
            raise SystemExit(
                f"Accuracy check failed, nothing written: mean {mean_px:.4f} px (limit {args.max_mean_px:g}), "
                f"max {max_px:.4f} px (limit {args.max_px:g})"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "glr_wgsl_fp16.bin"
    plan_path = args.out_dir / "glr_wgsl_plan.json"
    bin_path.write_bytes(weights_bytes)
    plan_path.write_text(json.dumps(plan, separators=(",", ":")))
    print(f"Wrote {bin_path} ({bin_path.stat().st_size/1e6:.2f} MB) and {plan_path} ({plan_path.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
