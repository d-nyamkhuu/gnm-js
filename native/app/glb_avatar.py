"""
Binary glTF 2.0 (.glb) avatar loader (with sparse & dense morph targets, morph normals,
vertex colors, UVs, embedded PNG textures, PBR materials, and scene extras) plus
OpenXRAvatarDriver ported from `src/lib/openxrAvatarDriver.ts`.
"""

from __future__ import annotations

import io
import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .math3d import mat4_trs, quat_from_axis_angle, quat_identity, quat_mul, quat_slerp, quat_to_rotvec, rotvec_to_quat
from .openxr_mapper import OPENXR_EXPRESSION_NAMES, OPENXR_BLENDSHAPE_COUNT, OpenXRIdx

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _norm_name(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


_CANONICAL_NORM_TO_IDX = {_norm_name(name): i for i, name in enumerate(OPENXR_EXPRESSION_NAMES)}

ARKIT_NAME_TO_OPENXR_INDEX: dict[str, int] = {
    "browdownleft": 0,
    "browdownright": 1,
    "cheekpuff": 2,
    "cheeksquintleft": 4,
    "cheeksquintright": 5,
    "mouthshruglower": 8,
    "mouthshrugupper": 9,
    "mouthdimpleleft": 10,
    "mouthdimpleright": 11,
    "eyeblinkleft": 12,
    "eyeblinkright": 13,
    "eyelookdownleft": 14,
    "eyelookdownright": 15,
    "eyelookoutleft": 16,
    "eyelookinright": 17,
    "eyelookinleft": 18,
    "eyelookoutright": 19,
    "eyelookupleft": 20,
    "eyelookupright": 21,
    "browinnerup": 22,
    "jawopen": 24,
    "jawleft": 25,
    "jawright": 26,
    "jawforward": 27,
    "eyesquintleft": 28,
    "eyesquintright": 29,
    "mouthfrownleft": 30,
    "mouthfrownright": 31,
    "mouthsmileleft": 32,
    "mouthsmileright": 33,
    "mouthfunnel": 34,
    "mouthpressleft": 38,
    "mouthpressright": 39,
    "mouthpucker": 40,
    "mouthstretchleft": 42,
    "mouthstretchright": 43,
    "mouthrolllower": 44,
    "mouthrollupper": 45,
    "mouthclose": 50,
    "mouthlowerdownleft": 51,
    "mouthlowerdownright": 52,
    "mouthleft": 53,
    "mouthright": 54,
    "nosesneerleft": 55,
    "nosesneerright": 56,
    "browouterupleft": 57,
    "browouterupright": 58,
    "eyewideleft": 59,
    "eyewideright": 60,
    "mouthupperupleft": 61,
    "mouthupperupright": 62,
    "tongueout": 63,
}

_DEFAULT_BONE_PATTERNS: tuple[tuple[str, ...], ...] = (
    ("cn_neckbase_jnt", "neck_base", "neckbase", "neck_01", "neck01"),
    ("cn_neckmid_jnt", "neck_mid", "neckmid", "neck_02", "neck02", "mixamorig:neck", "mixamorigneck", "neck"),
    ("cn_head_jnt", "m_head", "mixamorig:head", "mixamorighead", "head"),
    ("lf_eye_jnt", "l_eye", "eye_l", "left_eye", "lefteye", "eyeball_l", "l_eyeball"),
    ("rt_eye_jnt", "r_eye", "eye_r", "right_eye", "righteye", "eyeball_r", "r_eyeball"),
)
_IGNORED_BONE_SUFFIXES = ("_end", "headtop", "headtop_end", "effector")


def _build_mirror_map() -> np.ndarray:
    by_name = {n: i for i, n in enumerate(OPENXR_EXPRESSION_NAMES)}
    out = np.arange(OPENXR_BLENDSHAPE_COUNT, dtype=np.int32)
    for i, name in enumerate(OPENXR_EXPRESSION_NAMES):
        swapped = name
        if name.endswith("L"):
            swapped = name[:-1] + "R"
        elif name.endswith("R"):
            swapped = name[:-1] + "L"
        elif name.endswith("LB"):
            swapped = name[:-2] + "RB"
        elif name.endswith("RB"):
            swapped = name[:-2] + "LB"
        elif name.endswith("LT"):
            swapped = name[:-2] + "RT"
        elif name.endswith("RT"):
            swapped = name[:-2] + "LT"
        elif "Left" in name:
            swapped = name.replace("Left", "Right")
        elif "Right" in name:
            swapped = name.replace("Right", "Left")
        out[i] = by_name.get(swapped, i)
    for a, b in (
        (OpenXRIdx.EYES_LOOK_LEFT_L, OpenXRIdx.EYES_LOOK_RIGHT_R),
        (OpenXRIdx.EYES_LOOK_RIGHT_L, OpenXRIdx.EYES_LOOK_LEFT_R),
        (OpenXRIdx.EYES_LOOK_UP_L, OpenXRIdx.EYES_LOOK_UP_R),
        (OpenXRIdx.EYES_LOOK_DOWN_L, OpenXRIdx.EYES_LOOK_DOWN_R),
    ):
        out[a], out[b] = b, a
    return out


MIRROR_INDEX_MAP = _build_mirror_map()


@dataclass
class GltfMaterial:
    name: str
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.65
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False
    texture_index: int | None = None


@dataclass
class GltfPrimitive:
    positions: np.ndarray  # [V, 3] float32
    normals: np.ndarray  # [V, 3] float32
    colors: np.ndarray  # [V, 3] float32 linear RGB
    uvs: np.ndarray  # [V, 2] float32
    indices: np.ndarray  # [I] uint32
    material_index: int
    has_vertex_color: bool
    has_uv: bool
    # Morph target deltas flattened as [T, V*3] float32 for fast vectorized BLAS blending
    morph_pos_deltas: np.ndarray | None = None  # [T, V*3]
    morph_nrm_deltas: np.ndarray | None = None  # [T, V*3]
    target_names: list[str] = field(default_factory=list)
    # Precomputed active mapping: list of (openxr_idx, morph_idx)
    openxr_bindings: list[tuple[int, int]] = field(default_factory=list)
    # Runtime blended vertex arrays (owned by primitive for zero-alloc updates)
    cur_positions: np.ndarray | None = None
    cur_normals: np.ndarray | None = None
    # Active target mask (skip zero-delta targets for huge speedup!)
    active_oxr_indices: np.ndarray | None = None
    active_pos_deltas: np.ndarray | None = None  # [K, V*3]
    active_nrm_deltas: np.ndarray | None = None  # [K, V*3]


@dataclass
class GltfMesh:
    name: str
    primitives: list[GltfPrimitive]
    target_names: list[str]


@dataclass
class GltfNode:
    index: int
    name: str
    translation: np.ndarray
    rest_quat: np.ndarray  # [x, y, z, w]
    quat: np.ndarray  # [x, y, z, w]
    scale: np.ndarray
    children: list[int]
    mesh_index: int | None
    world_matrix: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))


@dataclass
class GlbAvatar:
    name: str
    path: Path
    nodes: list[GltfNode]
    root_nodes: list[int]
    meshes: list[GltfMesh]
    materials: list[GltfMaterial]
    textures_rgba: list[np.ndarray]  # list of [H, W, 4] uint8 (flipped bottom-up or top-down as loaded)
    extras: dict

    def update_world_matrices(self) -> None:
        def visit(idx: int, parent_m: np.ndarray) -> None:
            node = self.nodes[idx]
            local_m = mat4_trs(node.translation, node.quat, node.scale)
            world_m = parent_m @ local_m
            node.world_matrix = world_m
            for ch in node.children:
                visit(ch, world_m)

        ident = np.eye(4, dtype=np.float32)
        for r in self.root_nodes:
            visit(r, ident)

    @classmethod
    def load(cls, path: Path) -> "GlbAvatar":
        raw = path.read_bytes()
        magic, version, total_len = struct.unpack_from("<III", raw, 0)
        if magic != 0x46546C67 or version != 2:
            raise ValueError(f"Unsupported GLB header in {path} (magic={hex(magic)}, ver={version})")

        pos = 12
        json_bytes = b""
        bin_bytes = b""
        while pos + 8 <= len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
            pos += 8
            chunk = raw[pos : pos + chunk_len]
            pos += chunk_len
            if chunk_type == 0x4E4F534A:
                json_bytes = chunk
            elif chunk_type == 0x004E4942:
                bin_bytes = chunk

        gltf = json.loads(json_bytes.decode("utf-8"))
        buffer_views = gltf.get("bufferViews", [])
        accessors = gltf.get("accessors", [])

        def read_accessor(acc_idx: int) -> np.ndarray:
            acc = accessors[acc_idx]
            comp_type = acc["componentType"]
            dtype = np.dtype(_COMPONENT_DTYPE[comp_type])
            count = int(acc["count"])
            n_comp = _TYPE_COUNT[acc["type"]]
            elem_bytes = dtype.itemsize * n_comp

            if "bufferView" in acc:
                bv = buffer_views[acc["bufferView"]]
                bv_off = int(bv.get("byteOffset", 0))
                acc_off = int(acc.get("byteOffset", 0))
                stride = int(bv.get("byteStride", 0))
                start = bv_off + acc_off
                if stride == 0 or stride == elem_bytes:
                    arr = np.frombuffer(bin_bytes, dtype=dtype, count=count * n_comp, offset=start).copy()
                    arr = arr.reshape(count, n_comp) if n_comp > 1 else arr
                else:
                    out = np.empty((count, n_comp), dtype=dtype)
                    for k in range(count):
                        row = np.frombuffer(bin_bytes, dtype=dtype, count=n_comp, offset=start + k * stride)
                        out[k] = row
                    arr = out if n_comp > 1 else out[:, 0]
            else:
                arr = np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)

            # Apply glTF 2.0 sparse accessor overrides
            if "sparse" in acc:
                sp = acc["sparse"]
                sp_cnt = int(sp["count"])
                if sp_cnt > 0:
                    idx_info = sp["indices"]
                    idx_bv = buffer_views[idx_info["bufferView"]]
                    idx_dt = np.dtype(_COMPONENT_DTYPE[idx_info["componentType"]])
                    idx_off = int(idx_bv.get("byteOffset", 0)) + int(idx_info.get("byteOffset", 0))
                    sp_idx = np.frombuffer(bin_bytes, dtype=idx_dt, count=sp_cnt, offset=idx_off)

                    val_info = sp["values"]
                    val_bv = buffer_views[val_info["bufferView"]]
                    val_off = int(val_bv.get("byteOffset", 0)) + int(val_info.get("byteOffset", 0))
                    sp_val = np.frombuffer(bin_bytes, dtype=dtype, count=sp_cnt * n_comp, offset=val_off)
                    if n_comp > 1:
                        sp_val = sp_val.reshape(sp_cnt, n_comp)
                    arr = arr.copy()
                    arr[sp_idx] = sp_val

            return arr

        # Decode embedded images / textures
        images_rgba: list[np.ndarray] = []
        for img_def in gltf.get("images", []):
            bv = buffer_views[img_def["bufferView"]]
            start = int(bv.get("byteOffset", 0))
            end = start + int(bv["byteLength"])
            pil_img = Image.open(io.BytesIO(bin_bytes[start:end])).convert("RGBA")
            images_rgba.append(np.asarray(pil_img, dtype=np.uint8))

        textures_rgba: list[np.ndarray] = []
        for tex_def in gltf.get("textures", []):
            src_idx = int(tex_def.get("source", 0))
            if 0 <= src_idx < len(images_rgba):
                textures_rgba.append(images_rgba[src_idx])

        # Materials
        materials: list[GltfMaterial] = []
        for mat_def in gltf.get("materials", []):
            pbr = mat_def.get("pbrMetallicRoughness", {})
            bc = tuple(float(v) for v in pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]))
            em = tuple(float(v) for v in mat_def.get("emissiveFactor", [0.0, 0.0, 0.0]))
            tex_idx = None
            if "baseColorTexture" in pbr:
                tex_idx = int(pbr["baseColorTexture"]["index"])
            materials.append(
                GltfMaterial(
                    name=mat_def.get("name", "mat"),
                    base_color=bc,  # type: ignore[arg-type]
                    metallic=float(pbr.get("metallicFactor", 1.0)),
                    roughness=float(pbr.get("roughnessFactor", 1.0)),
                    emissive=em,  # type: ignore[arg-type]
                    double_sided=bool(mat_def.get("doubleSided", False)),
                    texture_index=tex_idx,
                )
            )
        if not materials:
            materials.append(GltfMaterial(name="default"))

        # Meshes
        meshes: list[GltfMesh] = []
        for m_def in gltf.get("meshes", []):
            t_names = list(m_def.get("extras", {}).get("targetNames", []))
            prims: list[GltfPrimitive] = []
            for p_def in m_def.get("primitives", []):
                attrs = p_def["attributes"]
                pos_arr = read_accessor(attrs["POSITION"]).astype(np.float32)
                v_cnt = len(pos_arr)
                if "NORMAL" in attrs:
                    nrm_arr = read_accessor(attrs["NORMAL"]).astype(np.float32)
                else:
                    nrm_arr = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (v_cnt, 1))
                has_col = "COLOR_0" in attrs
                if has_col:
                    col_raw = read_accessor(attrs["COLOR_0"])
                    if col_raw.dtype == np.uint8:
                        col_arr = (col_raw[:, :3].astype(np.float32) / 255.0)
                    elif col_raw.dtype == np.uint16:
                        col_arr = (col_raw[:, :3].astype(np.float32) / 65535.0)
                    else:
                        col_arr = col_raw[:, :3].astype(np.float32)
                else:
                    col_arr = np.ones((v_cnt, 3), dtype=np.float32)

                has_uv = "TEXCOORD_0" in attrs
                if has_uv:
                    uv_arr = read_accessor(attrs["TEXCOORD_0"]).astype(np.float32)
                else:
                    uv_arr = np.zeros((v_cnt, 2), dtype=np.float32)

                if "indices" in p_def:
                    idx_arr = read_accessor(p_def["indices"]).astype(np.uint32).reshape(-1)
                else:
                    idx_arr = np.arange(v_cnt, dtype=np.uint32)

                targets = p_def.get("targets", [])
                pos_deltas = None
                nrm_deltas = None
                if targets:
                    n_t = len(targets)
                    pos_deltas = np.zeros((n_t, v_cnt * 3), dtype=np.float32)
                    has_any_nrm = any("NORMAL" in td for td in targets)
                    if has_any_nrm:
                        nrm_deltas = np.zeros((n_t, v_cnt * 3), dtype=np.float32)
                    for ti, td in enumerate(targets):
                        if "POSITION" in td:
                            pos_deltas[ti] = read_accessor(td["POSITION"]).astype(np.float32).reshape(-1)
                        if nrm_deltas is not None and "NORMAL" in td:
                            nrm_deltas[ti] = read_accessor(td["NORMAL"]).astype(np.float32).reshape(-1)

                prims.append(
                    GltfPrimitive(
                        positions=np.ascontiguousarray(pos_arr),
                        normals=np.ascontiguousarray(nrm_arr),
                        colors=np.ascontiguousarray(col_arr),
                        uvs=np.ascontiguousarray(uv_arr),
                        indices=np.ascontiguousarray(idx_arr),
                        material_index=int(p_def.get("material", 0)),
                        has_vertex_color=has_col,
                        has_uv=has_uv,
                        morph_pos_deltas=pos_deltas,
                        morph_nrm_deltas=nrm_deltas,
                        target_names=t_names,
                        cur_positions=pos_arr.copy() if pos_deltas is not None else None,
                        cur_normals=nrm_arr.copy() if nrm_deltas is not None else None,
                    )
                )
            meshes.append(GltfMesh(name=m_def.get("name", "mesh"), primitives=prims, target_names=t_names))

        # Nodes
        nodes: list[GltfNode] = []
        for idx, n_def in enumerate(gltf.get("nodes", [])):
            t = np.array(n_def.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32)
            r = np.array(n_def.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32)
            s = np.array(n_def.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
            nodes.append(
                GltfNode(
                    index=idx,
                    name=n_def.get("name", f"node_{idx}"),
                    translation=t,
                    rest_quat=r.copy(),
                    quat=r.copy(),
                    scale=s,
                    children=[int(c) for c in n_def.get("children", [])],
                    mesh_index=int(n_def["mesh"]) if "mesh" in n_def else None,
                )
            )

        scene_idx = int(gltf.get("scene", 0))
        scene = gltf.get("scenes", [{}])[scene_idx]
        root_nodes = [int(i) for i in scene.get("nodes", [])]
        extras = dict(scene.get("extras", {}))
        display_name = str(extras.get("character", path.stem))

        avatar = cls(
            name=display_name,
            path=path,
            nodes=nodes,
            root_nodes=root_nodes,
            meshes=meshes,
            materials=materials,
            textures_rgba=textures_rgba,
            extras=extras,
        )
        avatar.update_world_matrices()
        return avatar


class OpenXRAvatarDriver:
    """Drives any loaded `GlbAvatar` from 68 OpenXR weights + head/eye rotations."""

    def __init__(
        self,
        avatar: GlbAvatar,
        mirror: bool = True,
        smoothing: float = 0.35,
        expression_gain: float = 1.0,
        neck_fractions: tuple[float, float, float] = (0.2, 0.3, 0.5),
    ) -> None:
        self.avatar = avatar
        self.mirror = mirror
        self.expression_gain = max(0.5, min(2.5, float(expression_gain)))
        self.neck_fractions = neck_fractions
        self.lid_follow = bool(avatar.extras.get("gnm_lid_follow", False))
        self.lip_seal = bool(avatar.extras.get("gnm_lip_seal", False))
        self._smoothing_lerp = max(0.18, min(0.90, 1.0 - smoothing * 0.72))

        self.target_weights = np.zeros(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32)
        self.current_weights = np.zeros(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32)
        self.target_head_q = quat_identity()
        self.current_head_q = quat_identity()
        self.target_left_eye_q = quat_identity()
        self.current_left_eye_q = quat_identity()
        self.target_right_eye_q = quat_identity()
        self.current_right_eye_q = quat_identity()

        # Bind 5 skeleton slots: neckBase, neckMid, head, leftEye, rightEye
        self.bone_slots: list[GltfNode | None] = [None] * 5
        for slot in range(5):
            for pat in _DEFAULT_BONE_PATTERNS[slot]:
                found = None
                for node in avatar.nodes:
                    low = node.name.lower()
                    if not low or any(low.endswith(sfx) for sfx in _IGNORED_BONE_SUFFIXES):
                        continue
                    if low == pat or pat in low:
                        found = node
                        break
                if found is not None:
                    self.bone_slots[slot] = found
                    break

        # Bind morph targets per primitive & compact non-zero deltas for instant CPU blending
        self.morph_prims: list[GltfPrimitive] = []
        max_matched = 0
        for mesh in avatar.meshes:
            for prim in mesh.primitives:
                if prim.morph_pos_deltas is None or not prim.target_names:
                    continue
                oxr_idxs: list[int] = []
                morph_idxs: list[int] = []
                matched = 0
                seen_oxr: set[int] = set()
                for m_idx, raw_name in enumerate(prim.target_names):
                    norm = _norm_name(raw_name)
                    oxr_i = _CANONICAL_NORM_TO_IDX.get(norm)
                    if oxr_i is None:
                        oxr_i = ARKIT_NAME_TO_OPENXR_INDEX.get(norm)
                    if oxr_i is None:
                        if norm == "tonguetipalveolar":
                            oxr_i = OpenXRIdx.TONGUE_UP
                        elif norm == "tonguetipinterdental":
                            oxr_i = OpenXRIdx.TONGUE_DOWN
                    if oxr_i is not None and oxr_i not in seen_oxr and m_idx < prim.morph_pos_deltas.shape[0]:
                        seen_oxr.add(oxr_i)
                        matched += 1
                        p_max = float(np.max(np.abs(prim.morph_pos_deltas[m_idx])))
                        n_max = (
                            float(np.max(np.abs(prim.morph_nrm_deltas[m_idx])))
                            if prim.morph_nrm_deltas is not None
                            else 0.0
                        )
                        if p_max > 1e-6 or n_max > 1e-6:
                            oxr_idxs.append(oxr_i)
                            morph_idxs.append(m_idx)

                max_matched = max(max_matched, matched)
                if oxr_idxs:
                    prim.active_oxr_indices = np.array(oxr_idxs, dtype=np.int32)
                    prim.active_pos_deltas = np.ascontiguousarray(prim.morph_pos_deltas[morph_idxs])
                    if prim.morph_nrm_deltas is not None:
                        prim.active_nrm_deltas = np.ascontiguousarray(prim.morph_nrm_deltas[morph_idxs])
                    prim.openxr_bindings = list(zip(oxr_idxs, morph_idxs))
                    self.morph_prims.append(prim)

        self.matched_morphs = max_matched
        self.matched_bones = sum(1 for b in self.bone_slots if b is not None)
        self.morph_dirty = True

    def set_mirror(self, mirror: bool) -> None:
        self.mirror = bool(mirror)

    def set_smoothing(self, alpha: float) -> None:
        self._smoothing_lerp = max(0.18, min(0.90, 1.0 - float(alpha) * 0.72))

    def set_expression_gain(self, gain: float) -> None:
        self.expression_gain = max(0.5, min(2.5, float(gain)))

    def apply_frame(
        self,
        openxr_weights: np.ndarray,
        head_rotvec: np.ndarray,
        left_eye_rotvec: np.ndarray,
        right_eye_rotvec: np.ndarray,
        immediate: bool = False,
    ) -> None:
        w = np.asarray(openxr_weights, dtype=np.float32)
        if self.mirror:
            tw = w[MIRROR_INDEX_MAP]
        else:
            tw = w.copy()
        tw = np.clip(np.nan_to_num(tw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        if abs(self.expression_gain - 1.0) > 1e-3:
            # Keep blink (12..13) and gaze (14..21) channels unscaled for clean eye dynamics
            gain = self.expression_gain
            tw[:12] = np.clip(tw[:12] * gain, 0.0, 1.0)
            tw[22:] = np.clip(tw[22:] * gain, 0.0, 1.0)

        if self.lip_seal:
            press = min(float(tw[OpenXRIdx.LIP_PRESSOR_L]), float(tw[OpenXRIdx.LIP_PRESSOR_R]))
            contact = max(float(tw[OpenXRIdx.LIPS_TOWARD]), press) * (1.0 - float(tw[OpenXRIdx.TONGUE_OUT]))
            tw[OpenXRIdx.JAW_DROP] *= 1.0 - contact
            for idx in range(OpenXRIdx.LIP_FUNNELER_LB, OpenXRIdx.LIP_FUNNELER_RT + 1):
                tw[idx] *= 1.0 - contact
            for side in (0, 1):
                tw[OpenXRIdx.LOWER_LIP_DEPRESSOR_L + side] *= 1.0 - contact
                tw[OpenXRIdx.UPPER_LIP_RAISER_L + side] *= 1.0 - contact

        self.target_weights[:] = tw

        hx = float(head_rotvec[0])
        hy = -float(head_rotvec[1]) if self.mirror else float(head_rotvec[1])
        hz = -float(head_rotvec[2]) if self.mirror else float(head_rotvec[2])
        self.target_head_q = rotvec_to_quat(hx, hy, hz)

        l_src = right_eye_rotvec if self.mirror else left_eye_rotvec
        r_src = left_eye_rotvec if self.mirror else right_eye_rotvec
        self.target_left_eye_q = self._gaze_quat(l_src, 0)
        self.target_right_eye_q = self._gaze_quat(r_src, 1)

        if immediate:
            self.current_weights[:] = self.target_weights
            self.current_head_q = self.target_head_q.copy()
            self.current_left_eye_q = self.target_left_eye_q.copy()
            self.current_right_eye_q = self.target_right_eye_q.copy()
            self._apply_pose_to_rig()

    def _gaze_quat(self, vec: np.ndarray, side: int) -> np.ndarray:
        w = self.target_weights
        pitch = float(vec[0])
        yaw = -float(vec[1]) if self.mirror else float(vec[1])
        q = rotvec_to_quat(pitch, yaw, 0.0)
        if self.bone_slots[3 + side] is not None:
            for idx in range(OpenXRIdx.EYES_LOOK_DOWN_L + side, OpenXRIdx.EYES_LOOK_UP_R + 1, 2):
                w[idx] *= (1.0 - float(w[OpenXRIdx.EYES_CLOSED_L + side])) if self.lid_follow else 0.0
            if self.lid_follow:
                open_amt = 1.0 - float(w[OpenXRIdx.EYES_CLOSED_L + side])
                w[OpenXRIdx.UPPER_LID_RAISER_L + side] *= open_amt
                w[OpenXRIdx.LID_TIGHTENER_L + side] *= open_amt
        return q

    def update(self, dt_sec: float) -> None:
        dt = min(0.06, max(0.001, float(dt_sec)))
        t = 1.0 - math.pow(1.0 - self._smoothing_lerp, dt * 30.0)
        t_eye = min(1.0, 1.0 - math.pow(1.0 - min(0.95, self._smoothing_lerp * 1.25), dt * 30.0))

        self.current_weights += (self.target_weights - self.current_weights) * t
        self.current_head_q = quat_slerp(self.current_head_q, self.target_head_q, t)
        self.current_left_eye_q = quat_slerp(self.current_left_eye_q, self.target_left_eye_q, t_eye)
        self.current_right_eye_q = quat_slerp(self.current_right_eye_q, self.target_right_eye_q, t_eye)
        self._apply_pose_to_rig()

    def reset_pose(self) -> None:
        self.target_weights.fill(0.0)
        self.current_weights.fill(0.0)
        self.target_head_q = quat_identity()
        self.current_head_q = quat_identity()
        self.target_left_eye_q = quat_identity()
        self.current_left_eye_q = quat_identity()
        self.target_right_eye_q = quat_identity()
        self.current_right_eye_q = quat_identity()
        self._apply_pose_to_rig()

    def _apply_pose_to_rig(self) -> None:
        # 1. Vectorized morph target blending
        cw = self.current_weights
        for prim in self.morph_prims:
            oxr_idx = prim.active_oxr_indices
            assert oxr_idx is not None and prim.active_pos_deltas is not None and prim.cur_positions is not None
            aw = cw[oxr_idx]
            nz = aw > 1e-4
            if np.any(nz):
                delta_p = aw[nz] @ prim.active_pos_deltas[nz]
                prim.cur_positions[:] = prim.positions + delta_p.reshape(-1, 3)
                if prim.active_nrm_deltas is not None and prim.cur_normals is not None:
                    delta_n = aw[nz] @ prim.active_nrm_deltas[nz]
                    n_sum = prim.normals + delta_n.reshape(-1, 3)
                    lens = np.linalg.norm(n_sum, axis=1, keepdims=True)
                    prim.cur_normals[:] = n_sum / np.maximum(lens, 1e-6)
            else:
                prim.cur_positions[:] = prim.positions
                if prim.cur_normals is not None:
                    prim.cur_normals[:] = prim.normals

        # 2. Split head quaternion across neckBase -> neckMid -> head (shortest-arc via quat_to_rotvec)
        head_rv = quat_to_rotvec(self.current_head_q)
        total_angle = float(np.linalg.norm(head_rv))
        if total_angle > 1e-5:
            axis = (head_rv / total_angle).astype(np.float32)
        else:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for slot in range(3):
            node = self.bone_slots[slot]
            if node is None:
                continue
            frac = 1.0 if (slot == 2 and self.bone_slots[0] is None and self.bone_slots[1] is None) else self.neck_fractions[slot]
            dq = quat_from_axis_angle(axis, total_angle * frac)
            node.quat = quat_mul(node.rest_quat, dq)

        if self.bone_slots[3] is not None:
            self.bone_slots[3].quat = quat_mul(self.bone_slots[3].rest_quat, self.current_left_eye_q)
        if self.bone_slots[4] is not None:
            self.bone_slots[4].quat = quat_mul(self.bone_slots[4].rest_quat, self.current_right_eye_q)

        self.avatar.update_world_matrices()
        self.morph_dirty = True
