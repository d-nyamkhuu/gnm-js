"""
Fuse JAX->TFLite->ONNX multi-head attention blocks (`Transpose+Reshape+BMM+Softmax+
Transpose+BMM+Transpose`) into standard ONNX opset-23 `Attention` nodes (`scale=1.0`,
`is_causal=0`), which TensorRT 11.5 compiles into native FlashAttention (`_gemm_mha_v2`),
build the fused TensorRT engine and check it against the FP32 TFLite model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import helper

from ._common import save_onnx_external
from .evaluate_accuracy import SPECS, add_check_args, build_checked_engine


def _get_perm(node: onnx.NodeProto) -> list[int] | None:
    if node.op_type != "Transpose":
        return None
    for a in node.attribute:
        if a.name == "perm":
            return list(a.ints)
    return None


def fuse_attention_to_opset23(in_onnx: Path, out_onnx: Path, min_fused: float) -> str:
    """Write the fused model and return the name of its input tensor."""
    print(f"Loading {in_onnx.name}...")
    model = onnx.load(str(in_onnx), load_external_data=True)
    nodes = list(model.graph.node)

    # Map tensor -> consumer node indices
    consumers: dict[str, list[int]] = {}
    for i, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(i)
    output_names = {o.name for o in model.graph.output}

    # Pre-detect exact 14-node attention blocks around each Softmax node
    replacements: dict[int, tuple[int, int, list[onnx.NodeProto]]] = {}
    skip: set[int] = set()
    fused_count = 0

    for si, sm_node in enumerate(nodes):
        if sm_node.op_type != "Softmax":
            continue
        if si >= 6 and si + 7 < len(nodes) and not any(k in skip for k in range(si - 6, si + 8)):
            seq = nodes[si - 6 : si + 8]
            types = [n.op_type for n in seq]
            expected_14 = [
                "Transpose", "Transpose", "Reshape", "Reshape", "MatMul", "Reshape", "Softmax",
                "Transpose", "Reshape", "Reshape", "Transpose", "MatMul", "Reshape", "Transpose",
            ]
            if types == expected_14:
                n_tq, n_tk, n_rq, n_rk, n_bmm1, n_rs, n_sm, n_tv, n_rv, n_rp, n_tp, n_bmm2, n_ro, n_to = seq
                perms = (_get_perm(n_tq), _get_perm(n_tk), _get_perm(n_tv), _get_perm(n_tp), _get_perm(n_to))
                if perms == ([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 3, 1], [0, 2, 1], [0, 3, 1, 2]) and (
                    n_rq.input[0] == n_tq.output[0]
                    and n_rk.input[0] == n_tk.output[0]
                    and n_bmm1.input[0] == n_rq.output[0]
                    and n_bmm1.input[1] == n_rk.output[0]
                    and n_rs.input[0] == n_bmm1.output[0]
                    and n_sm.input[0] == n_rs.output[0]
                    and n_rv.input[0] == n_tv.output[0]
                    and n_rp.input[0] == n_sm.output[0]
                    and n_tp.input[0] == n_rp.output[0]
                    and n_bmm2.input[0] == n_rv.output[0]
                    and n_bmm2.input[1] == n_tp.output[0]
                    and n_ro.input[0] == n_bmm2.output[0]
                    and n_to.input[0] == n_ro.output[0]
                ):
                    inter_outs = {n.output[0] for n in seq[:-1]}
                    escapes = any(
                        t in output_names or any(c < si - 6 or c > si + 7 for c in consumers.get(t, []))
                        for t in inter_outs
                    )
                    if not escapes:
                        q_in, k_in, v_in, out_name = n_tq.input[0], n_tk.input[0], n_tv.input[0], n_to.output[0]
                        new_block = [
                            helper.make_node("Transpose", [q_in], [f"fa_q_{si}"], name=f"FA_Tq_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Transpose", [k_in], [f"fa_k_{si}"], name=f"FA_Tk_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Transpose", [v_in], [f"fa_v_{si}"], name=f"FA_Tv_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Attention", [f"fa_q_{si}", f"fa_k_{si}", f"fa_v_{si}"], [f"fa_out_{si}"], name=f"FA_Attn_{si}", scale=1.0, is_causal=0),
                            helper.make_node("Transpose", [f"fa_out_{si}"], [out_name], name=f"FA_To_{si}", perm=[0, 2, 1, 3]),
                        ]
                        replacements[si - 6] = (si - 6, si + 7, new_block)
                        skip.update(range(si - 6, si + 8))
                        fused_count += 1
                        continue

        # 8-node pattern (gmr_head: direct 4D BMM without Reshape wrappers)
        if si >= 3 and si + 4 < len(nodes) and not any(k in skip for k in range(si - 3, si + 5)):
            seq = nodes[si - 3 : si + 5]
            types = [n.op_type for n in seq]
            expected_8 = ["Transpose", "Transpose", "MatMul", "Softmax", "Transpose", "Transpose", "MatMul", "Transpose"]
            if types == expected_8:
                n_tq, n_tk, n_bmm1, n_sm, n_tv, n_tp, n_bmm2, n_to = seq
                perms = (_get_perm(n_tq), _get_perm(n_tk), _get_perm(n_tv), _get_perm(n_tp), _get_perm(n_to))
                if perms == ([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 3, 1], [0, 1, 3, 2], [0, 3, 1, 2]) and (
                    n_bmm1.input[0] == n_tq.output[0]
                    and n_bmm1.input[1] == n_tk.output[0]
                    and n_sm.input[0] == n_bmm1.output[0]
                    and n_tp.input[0] == n_sm.output[0]
                    and n_bmm2.input[0] == n_tv.output[0]
                    and n_bmm2.input[1] == n_tp.output[0]
                    and n_to.input[0] == n_bmm2.output[0]
                ):
                    inter_outs = {n.output[0] for n in seq[:-1]}
                    escapes = any(
                        t in output_names or any(c < si - 3 or c > si + 4 for c in consumers.get(t, []))
                        for t in inter_outs
                    )
                    if not escapes:
                        q_in, k_in, v_in, out_name = n_tq.input[0], n_tk.input[0], n_tv.input[0], n_to.output[0]
                        new_block = [
                            helper.make_node("Transpose", [q_in], [f"fa_q_{si}"], name=f"FA_Tq_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Transpose", [k_in], [f"fa_k_{si}"], name=f"FA_Tk_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Transpose", [v_in], [f"fa_v_{si}"], name=f"FA_Tv_{si}", perm=[0, 2, 1, 3]),
                            helper.make_node("Attention", [f"fa_q_{si}", f"fa_k_{si}", f"fa_v_{si}"], [f"fa_out_{si}"], name=f"FA_Attn_{si}", scale=1.0, is_causal=0),
                            helper.make_node("Transpose", [f"fa_out_{si}"], [out_name], name=f"FA_To_{si}", perm=[0, 2, 1, 3]),
                        ]
                        replacements[si - 3] = (si - 3, si + 4, new_block)
                        skip.update(range(si - 3, si + 5))
                        fused_count += 1
                        continue

    total = sum(n.op_type == "Softmax" for n in nodes)
    print(f"Fused {fused_count} of {total} attention blocks into ONNX opset-23 `Attention` (scale=1.0)")
    if fused_count == 0 or fused_count < min_fused * total:
        raise SystemExit(
            f"Only {fused_count} of {total} attention blocks matched (--min-fused {min_fused:g}). "
            "The attention pattern has probably changed; inspect the permutations."
        )

    new_nodes: list[onnx.NodeProto] = []
    for i, n in enumerate(nodes):
        if i in replacements:
            new_nodes.extend(replacements[i][2])
        elif i in skip:
            continue
        else:
            new_nodes.append(n)

    # Drop unused shape initializers cleanly
    used_inputs = {inp for n in new_nodes for inp in n.input if inp}
    new_inits = [t for t in model.graph.initializer if t.name in used_inputs]

    g = helper.make_graph(
        new_nodes,
        model.graph.name,
        list(model.graph.input),
        list(model.graph.output),
        initializer=new_inits,
    )
    out_model = helper.make_model(
        g,
        producer_name="gnm-tracker-flash-attn",
        opset_imports=[helper.make_opsetid("", 23)],
    )
    out_model.ir_version = 10

    save_onnx_external(out_model, out_onnx)
    input_name = model.graph.input[0].name
    del model, out_model
    return input_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse attention blocks and build the FlashAttention engine")
    parser.add_argument("--in-onnx", type=Path, required=True)
    parser.add_argument("--out-onnx", type=Path, required=True)
    parser.add_argument("--out-engine", type=Path, help="Also build and check an engine (default: ONNX only)")
    parser.add_argument("--workspace-mb", type=int, default=1536)
    parser.add_argument("--min-fused", type=float, default=0.9, help="Smallest fraction of blocks that must fuse")
    add_check_args(parser)
    args = parser.parse_args()

    input_name = fuse_attention_to_opset23(args.in_onnx, args.out_onnx, args.min_fused)
    if args.out_engine is None:
        return
    model = next(m for m, spec in SPECS.items() if spec.input_name == input_name)
    # model.tflite, the reference, sits next to the ONNX files
    build_checked_engine(
        args.out_onnx, args.out_engine, model, "fp16", args.in_onnx.parent, args.workspace_mb, args
    )


if __name__ == "__main__":
    main()
