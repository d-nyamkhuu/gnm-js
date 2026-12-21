#!/usr/bin/env python3
"""Extract a compact 729-landmark GNM v4.0 binary bundle for browser inference.

Slices `gnm_head.npz` to ONLY the 729 GLR landmark vertex indices so the
real-time 3D Gauss-Newton fitter runs in < 2 ms/frame in JavaScript with a
< 1 MB asset download instead of the full 54 MB 17,821-vertex model.

Uses Python standard library only (no NumPy required).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import pathlib
import struct
import zipfile
from typing import Any


def read_npy_from_zip(zf: zipfile.ZipFile, name: str) -> tuple[dict[str, Any], bytes]:
  with zf.open(name) as f:
    magic = f.read(6)
    if magic != b"\x93NUMPY":
      raise ValueError(f"Invalid .npy magic in {name}: {magic!r}")
    major, _minor = struct.unpack("<BB", f.read(2))
    hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
    hdr = ast.literal_eval(f.read(hlen).decode("latin1").strip())
    return hdr, f.read()


def decode_unicode_array(hdr: dict[str, Any], raw: bytes) -> list[str]:
  descr = hdr["descr"]
  assert descr.startswith("<U"), f"Unexpected unicode descr: {descr}"
  char_width = int(descr[2:])
  count = hdr["shape"][0]
  stride = char_width * 4
  return [
      raw[i * stride : (i + 1) * stride].decode("utf-32le").rstrip("\x00")
      for i in range(count)
  ]


def pack_f16_list(values: list[float]) -> bytes:
  return struct.pack(f"<{len(values)}e", *values)


def pack_f32_list(values: list[float]) -> bytes:
  return struct.pack(f"<{len(values)}f", *values)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--gnm-npz", required=True, type=pathlib.Path)
  parser.add_argument("--glr-metadata", required=True, type=pathlib.Path)
  parser.add_argument("--mapper-metadata", required=True, type=pathlib.Path)
  parser.add_argument("--out-dir", required=True, type=pathlib.Path)
  parser.add_argument("--identity-dims", type=int, default=48)
  parser.add_argument("--left-eye-dims", type=int, default=32)
  parser.add_argument("--right-eye-dims", type=int, default=32)
  parser.add_argument("--lower-face-dims", type=int, default=64)
  parser.add_argument("--tongue-dims", type=int, default=24)
  args = parser.parse_args()

  glr_meta = json.loads(args.glr_metadata.read_text(encoding="utf-8"))
  mapper_meta = json.loads(args.mapper_metadata.read_text(encoding="utf-8"))

  lm_task = glr_meta["signatures"][0]["tasks"][0]["landmarks"]
  lm_indices: list[int] = lm_task["landmark_indices"]
  num_lm = len(lm_indices)
  assert num_lm == 729, f"Expected 729 landmarks, got {num_lm}"

  connectivity_flat: list[int] = []
  for edge in lm_task["connectivity"]:
    connectivity_flat.append(int(edge["first"]))
    connectivity_flat.append(int(edge["second"]))

  with zipfile.ZipFile(args.gnm_npz) as zf:
    # Template vertices (17821, 3) float32
    hdr, raw = read_npy_from_zip(zf, "template_vertex_positions.npy")
    num_verts = hdr["shape"][0]
    template_lm: list[float] = []
    for vi in lm_indices:
      off = vi * 12
      template_lm.extend(struct.unpack_from("<3f", raw, off))

    # Template joints (4, 3) float32
    hdr, raw = read_npy_from_zip(zf, "template_joint_positions.npy")
    num_joints = hdr["shape"][0]
    template_joints = list(struct.unpack(f"<{num_joints * 3}f", raw))

    # Joint names & parents
    hdr, raw = read_npy_from_zip(zf, "joint_names.npy")
    joint_names = decode_unicode_array(hdr, raw)
    hdr, raw = read_npy_from_zip(zf, "joint_parent_indices.npy")
    joint_parents = list(struct.unpack(f"<{num_joints}i", raw))

    # Skinning weights (4, 17821) float32 -> (4, 729)
    hdr, raw = read_npy_from_zip(zf, "skinning_weights.npy")
    skinning_lm: list[float] = []
    for j in range(num_joints):
      row_off = j * num_verts * 4
      for vi in lm_indices:
        skinning_lm.append(struct.unpack_from("<f", raw, row_off + vi * 4)[0])

    # Vertex groups to identify tongue & rigid landmarks
    hdr, raw = read_npy_from_zip(zf, "vertex_group_names.npy")
    vg_names = decode_unicode_array(hdr, raw)
    hdr, raw = read_npy_from_zip(zf, "vertex_groups.npy")
    tongue_vg_idx = [i for i, n in enumerate(vg_names) if "tongue" in n.lower()]
    tongue_lm_set: set[int] = set()
    for vg_i in tongue_vg_idx:
      row_off = vg_i * num_verts * 4
      for li, vi in enumerate(lm_indices):
        if struct.unpack_from("<f", raw, row_off + vi * 4)[0] > 0.5:
          tongue_lm_set.add(li)
    tongue_lm_indices = sorted(tongue_lm_set)

    # Left eye / right eye landmark indices from skinning weights
    left_eye_lm = [li for li in range(num_lm) if skinning_lm[2 * num_lm + li] > 0.5]
    right_eye_lm = [li for li in range(num_lm) if skinning_lm[3 * num_lm + li] > 0.5]

    # Identity names & basis: keep top `identity_dims` head components
    hdr, raw = read_npy_from_zip(zf, "identity_names.npy")
    id_names = decode_unicode_array(hdr, raw)
    head_id_indices = [i for i, n in enumerate(id_names) if n.startswith("head_")][: args.identity_dims]
    k_id = len(head_id_indices)

    hdr, raw = read_npy_from_zip(zf, "vertex_identity_basis.npy")
    id_basis_lm: list[float] = []
    stride_v = num_verts * 12
    for ci in head_id_indices:
      comp_off = ci * stride_v
      for vi in lm_indices:
        id_basis_lm.extend(struct.unpack_from("<3f", raw, comp_off + vi * 12))

    hdr, raw = read_npy_from_zip(zf, "joint_identity_basis.npy")
    joint_id_basis: list[float] = []
    stride_j = num_joints * 12
    for ci in head_id_indices:
      joint_id_basis.extend(struct.unpack_from(f"<{num_joints * 3}f", raw, ci * stride_j))

    # Expression names & regional PCA selection
    hdr, raw = read_npy_from_zip(zf, "expression_names.npy")
    exp_names = decode_unicode_array(hdr, raw)
    region_limits = {
        "left_eye_region": args.left_eye_dims,
        "right_eye_region": args.right_eye_dims,
        "lower_face_region": args.lower_face_dims,
        "tongue": args.tongue_dims,
    }
    selected_exp_indices: list[int] = []
    region_ranges: dict[str, list[int]] = {}
    for region, limit in region_limits.items():
      start = len(selected_exp_indices)
      matches = [i for i, n in enumerate(exp_names) if n.startswith(region + "_")][:limit]
      selected_exp_indices.extend(matches)
      region_ranges[region] = [start, len(selected_exp_indices)]

    k_exp = len(selected_exp_indices)

    # Extract expression basis on 729 landmarks & measure energy captured + rigidness per landmark
    hdr, raw = read_npy_from_zip(zf, "expression_basis.npy")
    total_exp = hdr["shape"][0]
    exp_energy_total = 0.0
    exp_energy_kept = 0.0
    lm_exp_energy = [0.0] * num_lm
    exp_basis_lm: list[float] = []
    selected_set = set(selected_exp_indices)

    # Compute per-landmark expression energy & total variance captured
    for ci in range(total_exp):
      comp_off = ci * stride_v
      comp_energy = 0.0
      for li, vi in enumerate(lm_indices):
        dx, dy, dz = struct.unpack_from("<3f", raw, comp_off + vi * 12)
        e2 = dx * dx + dy * dy + dz * dz
        comp_energy += e2
        lm_exp_energy[li] += e2
      exp_energy_total += comp_energy
      if ci in selected_set:
        exp_energy_kept += comp_energy

    for ci in selected_exp_indices:
      comp_off = ci * stride_v
      for vi in lm_indices:
        exp_basis_lm.extend(struct.unpack_from("<3f", raw, comp_off + vi * 12))

    # Rigid anchors: front-facing upper-face landmarks (nose bridge, eye corners,
    # glabella) with lowest expression deformation — excludes back-of-head/ears.
    rigid_candidates = []
    for li in range(num_lm):
      if (
          skinning_lm[1 * num_lm + li] > 0.95
          and li not in tongue_lm_set
          and li not in left_eye_lm
          and li not in right_eye_lm
      ):
        vy = template_lm[li * 3 + 1]
        vz = template_lm[li * 3 + 2]
        if vz > 0.055 and vy > 0.255:
          rigid_candidates.append((lm_exp_energy[li], li))
    rigid_candidates.sort()
    rigid_anchor_indices = [li for _, li in rigid_candidates[:72]]

    # Per-eye socket reference landmarks (nearest rigid/low-motion skin vertices
    # to each eyeball center, e.g. inner/outer eye corners) to remove global
    # head-alignment bias when solving iris rotation.
    def find_eye_socket_anchors(joint_idx: int) -> list[int]:
      jx = template_joints[joint_idx * 3]
      jy = template_joints[joint_idx * 3 + 1]
      jz = template_joints[joint_idx * 3 + 2]
      cands = []
      for li in range(num_lm):
        if (
            skinning_lm[1 * num_lm + li] > 0.95
            and li not in tongue_lm_set
            and li not in left_eye_lm
            and li not in right_eye_lm
        ):
          vx = template_lm[li * 3]
          vy = template_lm[li * 3 + 1]
          vz = template_lm[li * 3 + 2]
          dist = math.sqrt((vx - jx) ** 2 + (vy - jy) ** 2 + (vz - jz) ** 2)
          if dist < 0.038:
            cands.append((lm_exp_energy[li] * 20.0 + dist, li))
      cands.sort()
      return [li for _, li in cands[:10]]

    left_eye_socket = find_eye_socket_anchors(2)
    right_eye_socket = find_eye_socket_anchors(3)

  # Pack binary bundle (4-byte aligned sections)
  args.out_dir.mkdir(parents=True, exist_ok=True)
  buf = bytearray()
  sections: dict[str, dict[str, Any]] = {}

  def add_section(name: str, data: bytes, dtype: str, shape: list[int]) -> None:
    while len(buf) % 4 != 0:
      buf.append(0)
    offset = len(buf)
    buf.extend(data)
    sections[name] = {
        "byteOffset": offset,
        "byteLength": len(data),
        "dtype": dtype,
        "shape": shape,
    }

  add_section("templateVertices", pack_f32_list(template_lm), "float32", [num_lm, 3])
  add_section("templateJoints", pack_f32_list(template_joints), "float32", [num_joints, 3])
  add_section("skinningWeights", pack_f32_list(skinning_lm), "float32", [num_joints, num_lm])
  add_section("jointIdentityBasis", pack_f32_list(joint_id_basis), "float32", [k_id, num_joints, 3])
  add_section("identityBasis", pack_f16_list(id_basis_lm), "float16", [k_id, num_lm, 3])
  add_section("expressionBasis", pack_f16_list(exp_basis_lm), "float16", [k_exp, num_lm, 3])

  bin_path = args.out_dir / "gnm_v4_landmarks.bin"
  bin_path.write_bytes(buf)

  meta = {
      "version": "v4_0",
      "numLandmarks": num_lm,
      "numJoints": num_joints,
      "jointNames": joint_names,
      "jointParents": joint_parents,
      "fullIdentityDim": len(id_names),
      "fullExpressionDim": total_exp,
      "identityIndices": head_id_indices,
      "expressionIndices": selected_exp_indices,
      "expressionRegionRanges": region_ranges,
      "openxrNames": mapper_meta["output_expression_names"],
      "roiInfo": glr_meta["roi_info"],
      "connectivity": connectivity_flat,
      "landmarkGroups": {
          "leftEye": left_eye_lm,
          "rightEye": right_eye_lm,
          "leftEyeSocket": left_eye_socket,
          "rightEyeSocket": right_eye_socket,
          "tongue": tongue_lm_indices,
          "rigidAnchors": rigid_anchor_indices,
      },
      "sections": sections,
  }

  json_path = args.out_dir / "gnm_v4_landmarks.json"
  json_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

  pct = 100.0 * exp_energy_kept / max(exp_energy_total, 1e-12)
  print(f"Wrote {bin_path} ({len(buf) / 1024:.1f} KiB)")
  print(f"Wrote {json_path} ({json_path.stat().st_size / 1024:.1f} KiB)")
  print(f"Identity dims: {k_id}, Expression dims: {k_exp} (captures {pct:.2f}% landmark expression variance)")
  print(
      f"Landmark groups: leftEye={len(left_eye_lm)}, rightEye={len(right_eye_lm)},"
      f" tongue={len(tongue_lm_indices)}, rigidAnchors={len(rigid_anchor_indices)}"
  )


if __name__ == "__main__":
  main()
