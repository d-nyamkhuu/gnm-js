#!/usr/bin/env python3
"""
Procedural 68-OpenXR stylized cartoon 3D Character Generator (`avatar1.glb` - `avatar4.glb`).

Generates 4 expressive, funny, stylized 3D characters in binary glTF 2.0 (`.glb`)
format with full Khronos `XR_ANDROID_face_tracking` compatibility:
  - 5 hierarchical rig joints: `cn_neckBase_jnt`, `cn_neckMid_jnt`, `cn_head_jnt`,
    `lf_eye_jnt`, `rt_eye_jnt`
  - All 68 canonical OpenXR morph targets (`BrowLowererL` .. `TongueDown`) in exact order
    using glTF 2.0 sparse accessors (~2.5 MB per character)
  - Enclosed dark 3D mouth cavity with upper/lower cartoon teeth and articulated 3D tongue
  - Smooth concentric 3D upper & lower eyelids that close cleanly over glossy eyeballs
  - Embedded 512x512 stylized cartoon gradient iris PNG textures

Characters:
  1. avatar1.glb — Bloop  (Goofy Mint-Teal Monster Buddy with horns & hoodie)
  2. avatar2.glb — Ribbit (Derpy Chubby Prince Frog with tilted gold crown)
  3. avatar3.glb — Mochi  (Dramatic Ginger Dumpling Cat with ears, whiskers & bell)
  4. avatar4.glb — Zorp   (Excitable Lavender Space Alien with glowing cyan antennae)
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

OPENXR_NAMES: List[str] = [
    "BrowLowererL",
    "BrowLowererR",
    "CheekPuffL",
    "CheekPuffR",
    "CheekRaiserL",
    "CheekRaiserR",
    "CheekSuckL",
    "CheekSuckR",
    "ChinRaiserB",
    "ChinRaiserT",
    "DimplerL",
    "DimplerR",
    "EyesClosedL",
    "EyesClosedR",
    "EyesLookDownL",
    "EyesLookDownR",
    "EyesLookLeftL",
    "EyesLookLeftR",
    "EyesLookRightL",
    "EyesLookRightR",
    "EyesLookUpL",
    "EyesLookUpR",
    "InnerBrowRaiserL",
    "InnerBrowRaiserR",
    "JawDrop",
    "JawSidewaysLeft",
    "JawSidewaysRight",
    "JawThrust",
    "LidTightenerL",
    "LidTightenerR",
    "LipCornerDepressorL",
    "LipCornerDepressorR",
    "LipCornerPullerL",
    "LipCornerPullerR",
    "LipFunnelerLB",
    "LipFunnelerLT",
    "LipFunnelerRB",
    "LipFunnelerRT",
    "LipPressorL",
    "LipPressorR",
    "LipPuckerL",
    "LipPuckerR",
    "LipStretcherL",
    "LipStretcherR",
    "LipSuckLB",
    "LipSuckLT",
    "LipSuckRB",
    "LipSuckRT",
    "LipTightenerL",
    "LipTightenerR",
    "LipsToward",
    "LowerLipDepressorL",
    "LowerLipDepressorR",
    "MouthLeft",
    "MouthRight",
    "NoseWrinklerL",
    "NoseWrinklerR",
    "OuterBrowRaiserL",
    "OuterBrowRaiserR",
    "UpperLidRaiserL",
    "UpperLidRaiserR",
    "UpperLipRaiserL",
    "UpperLipRaiserR",
    "TongueOut",
    "TongueLeft",
    "TongueRight",
    "TongueUp",
    "TongueDown",
]
IDX = {name: i for i, name in enumerate(OPENXR_NAMES)}


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_smooth_normals(pos: np.ndarray, idx: np.ndarray, weld_pairs: Optional[List[Tuple[int, int]]] = None) -> np.ndarray:
    tris = idx.reshape(-1, 3)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(pos, dtype=np.float64)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)

    if weld_pairs:
        for a, b in weld_pairs:
            avg = normals[a] + normals[b]
            normals[a] = avg
            normals[b] = avg

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-12, normals / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
    return normals.astype(np.float32)


def make_sphere(
    n_lat: int,
    n_lon: int,
    radius: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    z_pole: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lats = np.linspace(0.0, math.pi, n_lat + 1)
    lons = np.linspace(0.0, 2.0 * math.pi, n_lon + 1)
    phi, theta = np.meshgrid(lats, lons, indexing="ij")
    sp = np.sin(phi)
    cp = np.cos(phi)
    st = np.sin(theta)
    ct = np.cos(theta)

    if z_pole:
        x = sp * ct * radius[0] + center[0]
        y = sp * st * radius[1] + center[1]
        z = cp * radius[2] + center[2]
    else:
        x = sp * st * radius[0] + center[0]
        y = cp * radius[1] + center[1]
        z = sp * ct * radius[2] + center[2]

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    u = (theta / (2.0 * math.pi)).reshape(-1)
    v = (phi / math.pi).reshape(-1)
    uv = np.stack([u, v], axis=-1).astype(np.float32)

    stride = n_lon + 1
    i0 = np.arange(n_lat)[:, None] * stride + np.arange(n_lon)[None, :]
    i1 = i0 + 1
    i2 = i0 + stride
    i3 = i2 + 1
    t1 = np.stack([i0, i2, i1], axis=-1)
    t2 = np.stack([i1, i2, i3], axis=-1)
    tris = np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)], axis=0).astype(np.uint32)
    mid = tris[len(tris) // 2]
    p0, p1, p2 = pos[mid[0]], pos[mid[1]], pos[mid[2]]
    fn = np.cross(p1 - p0, p2 - p0)
    out = (p0 + p1 + p2) / 3.0 - np.array(center, dtype=np.float32)
    if np.dot(fn, out) < 0:
        tris = tris[:, [0, 2, 1]]
    return pos, uv, tris.reshape(-1)


def make_torus(
    major_r: float,
    minor_r: float,
    center: Tuple[float, float, float],
    n_major: int = 40,
    n_minor: int = 16,
    tilt_z_deg: float = 0.0,
    dip_front: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds a seamless closed torus (no normal seam!) in the XZ plane."""
    u = np.linspace(0.0, 2.0 * math.pi, n_major, endpoint=False)
    v = np.linspace(0.0, 2.0 * math.pi, n_minor, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    r = major_r + minor_r * np.cos(vv)
    lx = r * np.cos(uu)
    ly = minor_r * np.sin(vv) - dip_front * np.sin(uu)
    lz = r * np.sin(uu)

    if abs(tilt_z_deg) > 1e-4:
        a = math.radians(tilt_z_deg)
        ca, sa = math.cos(a), math.sin(a)
        rx = lx * ca - ly * sa
        ry = lx * sa + ly * ca
        lx, ly = rx, ry

    pos = np.stack([lx + center[0], ly + center[1], lz + center[2]], axis=-1).reshape(-1, 3).astype(np.float32)

    tris = []
    for i in range(n_major):
        inext = (i + 1) % n_major
        for j in range(n_minor):
            jnext = (j + 1) % n_minor
            a = i * n_minor + j
            b = inext * n_minor + j
            c = i * n_minor + jnext
            d = inext * n_minor + jnext
            tris.append([a, b, c])
            tris.append([b, d, c])
    idx = np.array(tris, dtype=np.uint32)
    # Check outward winding on outer rim vertex (i=0, j=0 -> +X)
    t0 = idx[0]
    p0, p1, p2 = pos[t0[0]], pos[t0[1]], pos[t0[2]]
    fn = np.cross(p1 - p0, p2 - p0)
    ring_c = np.array([center[0] + major_r, center[1], center[2]], dtype=np.float32)
    if np.dot(fn, (p0 + p1 + p2) / 3.0 - ring_c) < 0:
        idx = idx[:, [0, 2, 1]]
    return pos, idx.reshape(-1)


def make_tube(
    centers: np.ndarray,
    radii: np.ndarray,
    n_seg: int = 20,
    cap_start: bool = True,
    cap_end: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(centers)
    tangents = np.zeros_like(centers)
    tangents[0] = centers[1] - centers[0]
    tangents[-1] = centers[-1] - centers[-2]
    if n > 2:
        tangents[1:-1] = centers[2:] - centers[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    normals = np.zeros_like(centers)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tangents[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    n0 = np.cross(tangents[0], ref)
    n0 /= np.linalg.norm(n0)
    normals[0] = n0
    for i in range(1, n):
        v = normals[i - 1] - np.dot(normals[i - 1], tangents[i]) * tangents[i]
        ln = np.linalg.norm(v)
        normals[i] = v / ln if ln > 1e-8 else normals[i - 1]
    binormals = np.cross(tangents, normals)

    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(ang)[None, :, None]
    sa = np.sin(ang)[None, :, None]

    rings = centers[:, None, :] + radii[:, None, None] * (ca * normals[:, None, :] + sa * binormals[:, None, :])
    verts = rings.reshape(-1, 3)

    tris: List[List[int]] = []
    for i in range(n - 1):
        b0 = i * n_seg
        b1 = (i + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append([b0 + j, b1 + j, b0 + jn])
            tris.append([b0 + jn, b1 + j, b1 + jn])

    verts_list = [verts]
    if cap_start:
        c_idx = len(verts)
        verts_list.append(centers[0:1])
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append([c_idx, jn, j])
    if cap_end:
        c_idx = sum(len(v) for v in verts_list)
        verts_list.append(centers[-1:])
        b = (n - 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append([c_idx, b + j, b + jn])

    pos = np.concatenate(verts_list, axis=0).astype(np.float32)
    idx = np.array(tris, dtype=np.uint32)
    if len(idx) > 0:
        p0, p1, p2 = pos[idx[0, 0]], pos[idx[0, 1]], pos[idx[0, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        mid = (p0 + p1 + p2) / 3.0
        if np.dot(fn, mid - centers[0]) < 0:
            idx = idx[:, [0, 2, 1]]
    return pos, idx.reshape(-1)


def make_eyeball_texture(
    iris_rgb: Tuple[float, float, float],
    ring_rgb: Tuple[float, float, float],
    pupil_scale: float = 1.0,
    cat_slit: bool = False,
) -> bytes:
    w, h = 512, 512
    u = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False)[None, :]
    v = np.linspace(0.0, math.pi, h)[:, None]
    # Polar UVs run from the front pole to the back of the globe. Paint
    # in projected coordinates so the catchlights stay circular.
    x, y = np.sin(v) * np.cos(u), np.sin(v) * np.sin(u)
    iris_r = 0.84
    pupil = pupil_scale * (0.57 if cat_slit else 0.55)
    sclera = np.array([1.0, 0.985, 0.97]) * (1 - 0.15 * smoothstep(0.75, 1.65, v))[:, :, None]
    rim = np.array([0.105, 0.065, 0.15])
    iris = np.array(iris_rgb) * (0.68 - 0.34 * y[:, :, None])
    glow = smoothstep(0.15, -0.75, y) * np.exp(-((v - 0.68) / 0.12) ** 2)
    iris += np.array(ring_rgb) * (0.39 * glow[:, :, None])
    iris += (0.038 * np.sin(36 * u + np.sin(7 * v)) * glow)[:, :, None]
    edge = smoothstep(iris_r - 0.13, iris_r - 0.04, v)[:, :, None]
    iris = iris * (1 - edge) + rim * edge
    pr = np.hypot(x / 0.82, y / 1.04) if cat_slit else v
    core = (1 - smoothstep(pupil - 0.02, pupil + 0.01, pr))[:, :, None]
    ink = np.array([0.065, 0.041, 0.11]) + np.array([0.12, 0.075, 0.15]) * smoothstep(0, -0.6, y)[:, :, None]
    iris = iris * (1 - core) + ink * core
    for cx, cy, radius, strength in [(-0.21, 0.30, 0.162, 1), (0.20, 0.12, 0.075, 0.98),
                                      (0.31, -0.42, 0.055, 0.83)]:
        dot = strength * (1 - smoothstep(radius - 0.012, radius + 0.012, np.hypot(x - cx, y - cy)))
        iris = iris * (1 - dot[:, :, None]) + dot[:, :, None]
    mask = smoothstep(iris_r + 0.012, iris_r - 0.012, v)[:, :, None]
    img = sclera * (1 - mask) + iris * mask

    arr = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@dataclass
class CharacterSpec:
    filename: str
    display_name: str
    kind: str
    head_rx: float
    head_ry: float
    head_rz: float
    pear_factor: float
    eye_x: float
    eye_y: float
    eye_z: float
    eye_r: float
    mouth_y: float
    mouth_half_w: float
    skin_rgb: Tuple[float, float, float]
    belly_rgb: Tuple[float, float, float]
    blush_rgb: Tuple[float, float, float]
    lip_rgb: Tuple[float, float, float]
    brow_rgb: Tuple[float, float, float]
    iris_rgb: Tuple[float, float, float]
    iris_ring_rgb: Tuple[float, float, float]
    collar_rgb: Tuple[float, float, float]
    collar_trim_rgb: Tuple[float, float, float]
    tongue_rgb: Tuple[float, float, float]
    cat_slit: bool = False
    buck_teeth: bool = False
    cat_fangs: bool = False


CHARACTERS: List[CharacterSpec] = [
    CharacterSpec(
        filename="avatar1.glb",
        display_name="Bloop",
        kind="monster",
        head_rx=0.118,
        head_ry=0.124,
        head_rz=0.112,
        pear_factor=0.22,
        eye_x=0.048,
        eye_y=0.018,
        eye_z=0.083,
        eye_r=0.035,
        mouth_y=-0.044,
        mouth_half_w=0.039,
        skin_rgb=(0.30, 0.80, 0.72),
        belly_rgb=(0.56, 0.91, 0.84),
        blush_rgb=(0.95, 0.56, 0.58),
        lip_rgb=(0.20, 0.56, 0.52),
        brow_rgb=(0.08, 0.30, 0.34),
        iris_rgb=(0.95, 0.62, 0.12),
        iris_ring_rgb=(1.0, 0.88, 0.42),
        collar_rgb=(0.46, 0.28, 0.72),
        collar_trim_rgb=(0.95, 0.78, 0.32),
        tongue_rgb=(0.95, 0.36, 0.46),
        buck_teeth=True,
    ),
    CharacterSpec(
        filename="avatar2.glb",
        display_name="Ribbit",
        kind="frog",
        head_rx=0.132,
        head_ry=0.098,
        head_rz=0.112,
        pear_factor=0.26,
        eye_x=0.056,
        eye_y=0.056,
        eye_z=0.074,
        eye_r=0.039,
        mouth_y=-0.022,
        mouth_half_w=0.055,
        skin_rgb=(0.51, 0.84, 0.31),
        belly_rgb=(0.92, 0.95, 0.64),
        blush_rgb=(0.96, 0.55, 0.56),
        lip_rgb=(0.30, 0.64, 0.22),
        brow_rgb=(0.20, 0.48, 0.12),
        iris_rgb=(0.96, 0.72, 0.10),
        iris_ring_rgb=(1.0, 0.94, 0.48),
        collar_rgb=(0.76, 0.16, 0.24),
        collar_trim_rgb=(0.96, 0.80, 0.24),
        tongue_rgb=(0.98, 0.42, 0.58),
    ),
    CharacterSpec(
        filename="avatar3.glb",
        display_name="Mochi",
        kind="cat",
        head_rx=0.124,
        head_ry=0.110,
        head_rz=0.112,
        pear_factor=0.22,
        eye_x=0.047,
        eye_y=0.019,
        eye_z=0.082,
        eye_r=0.035,
        mouth_y=-0.044,
        mouth_half_w=0.032,
        skin_rgb=(0.95, 0.60, 0.26),
        belly_rgb=(0.99, 0.94, 0.84),
        blush_rgb=(0.98, 0.56, 0.54),
        lip_rgb=(0.86, 0.44, 0.36),
        brow_rgb=(0.56, 0.28, 0.10),
        iris_rgb=(0.18, 0.78, 0.42),
        iris_ring_rgb=(0.74, 0.98, 0.46),
        collar_rgb=(0.95, 0.88, 0.78),
        collar_trim_rgb=(0.86, 0.20, 0.22),
        tongue_rgb=(0.96, 0.44, 0.54),
        cat_slit=True,
        cat_fangs=True,
    ),
    CharacterSpec(
        filename="avatar4.glb",
        display_name="Zorp",
        kind="alien",
        head_rx=0.112,
        head_ry=0.128,
        head_rz=0.108,
        pear_factor=-0.06,
        eye_x=0.048,
        eye_y=0.015,
        eye_z=0.081,
        eye_r=0.038,
        mouth_y=-0.048,
        mouth_half_w=0.035,
        skin_rgb=(0.69, 0.52, 0.97),
        belly_rgb=(0.82, 0.74, 0.99),
        blush_rgb=(0.96, 0.52, 0.78),
        lip_rgb=(0.44, 0.28, 0.72),
        brow_rgb=(0.24, 0.12, 0.48),
        iris_rgb=(0.14, 0.76, 0.98),
        iris_ring_rgb=(0.70, 0.98, 1.0),
        collar_rgb=(0.90, 0.92, 0.96),
        collar_trim_rgb=(0.98, 0.46, 0.14),
        tongue_rgb=(0.98, 0.30, 0.68),
    ),
]


class PrimitiveBuilder:
    def __init__(self, material_idx: int, morph_normals: bool = False):
        self.morph_normals = morph_normals
        self.material_idx = material_idx
        self.pos_parts: List[np.ndarray] = []
        self.col_parts: List[np.ndarray] = []
        self.idx_parts: List[np.ndarray] = []
        self.morph_parts: List[np.ndarray] = []
        self.weld_pairs: List[Tuple[int, int]] = []
        self.vert_count = 0

    def add(
        self,
        pos: np.ndarray,
        idx: np.ndarray,
        rgb_srgb: np.ndarray,
        morphs: Optional[np.ndarray] = None,
        weld_pairs: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        v = len(pos)
        col = np.tile(rgb_srgb[None, :], (v, 1)) if rgb_srgb.ndim == 1 else rgb_srgb
        col_lin = srgb_to_linear(col.astype(np.float32))
        if morphs is None:
            morphs = np.zeros((v, 68, 3), dtype=np.float32)
        off = self.vert_count
        self.pos_parts.append(pos.astype(np.float32))
        self.col_parts.append(col_lin.astype(np.float32))
        self.idx_parts.append(idx.astype(np.uint32) + off)
        self.morph_parts.append(morphs.astype(np.float32))
        if weld_pairs:
            self.weld_pairs.extend((a + off, b + off) for a, b in weld_pairs)
        self.vert_count += v

    def finalize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = np.concatenate(self.pos_parts, axis=0)
        col = np.concatenate(self.col_parts, axis=0)
        idx = np.concatenate(self.idx_parts, axis=0)
        morphs = np.concatenate(self.morph_parts, axis=0)
        normals = compute_smooth_normals(pos, idx, weld_pairs=self.weld_pairs)
        return pos, normals, col, idx, morphs


def build_sculpted_head_with_mouth(
    spec: CharacterSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Builds a smooth high-resolution stylized head with welded cheek/back normals (zero horizontal seam!),
    plus a SEPARATE double-sided deep maroon inner oral cavity mesh so opening the mouth NEVER
    reveals the neck or background slits!
    """
    n_lat = 64
    n_lon = 112

    mouth_lat = math.acos(max(-0.92, min(0.92, spec.mouth_y / spec.head_ry)))
    lats_top = np.linspace(0.0, mouth_lat, n_lat // 2 + 1)
    lats_bot = np.linspace(mouth_lat, math.pi, n_lat // 2 + 1)
    split_row = len(lats_top) - 1
    lats = np.concatenate([lats_top, lats_bot])
    n_rows = len(lats)

    # Concentrate longitudes on the snout for smoother small mouths.
    lons = np.linspace(-math.pi, math.pi, n_lon + 1)
    lons -= 0.36 * np.sin(lons)
    phi, theta = np.meshgrid(lats, lons, indexing="ij")

    sp = np.sin(phi)
    cp = np.cos(phi)
    st = np.sin(theta)
    ct = np.cos(theta)

    ny = cp
    scale_xz = 1.0 - spec.pear_factor * ny * 0.40
    x = sp * st * spec.head_rx * scale_xz
    y = cp * spec.head_ry
    z = sp * ct * spec.head_rz * (1.0 - 0.06 * np.clip(-ct, 0.0, 1.0))

    # 1. Soft chubby cheek pads
    cheek_l = np.exp(-(((x - spec.head_rx * 0.56) / 0.048) ** 2 + ((y - (spec.mouth_y + 0.022)) / 0.040) ** 2 + ((z - 0.068) / 0.055) ** 2))
    cheek_r = np.exp(-(((x + spec.head_rx * 0.56) / 0.048) ** 2 + ((y - (spec.mouth_y + 0.022)) / 0.040) ** 2 + ((z - 0.068) / 0.055) ** 2))
    cheek_amt = 0.012 if spec.kind in ("cat", "monster", "frog") else 0.008
    x += cheek_amt * (cheek_l - cheek_r)
    z += cheek_amt * 0.85 * (cheek_l + cheek_r)

    # 2. Character snout / nose / frog eye domes
    front_mask = np.clip(ct, 0.0, 1.0)
    if spec.kind == "cat":
        muz_l = np.exp(-(((x - 0.020) / 0.023) ** 2 + ((y - (spec.mouth_y + 0.022)) / 0.017) ** 2)) * front_mask
        muz_r = np.exp(-(((x + 0.020) / 0.023) ** 2 + ((y - (spec.mouth_y + 0.022)) / 0.017) ** 2)) * front_mask
        z += 0.010 * (muz_l + muz_r)
    elif spec.kind == "monster":
        nose = np.exp(-((x / 0.027) ** 2 + ((y + 0.004) / 0.019) ** 2)) * front_mask
        z += 0.006 * nose
        y -= 0.004 * nose
    elif spec.kind == "frog":
        for sx in (-1.0, 1.0):
            d_turret = np.sqrt((x - sx * spec.eye_x) ** 2 + (y - spec.eye_y) ** 2 + (z - (spec.eye_z - 0.012)) ** 2)
            turret = np.exp(-((d_turret / (spec.eye_r * 1.48)) ** 2))
            y += 0.032 * turret
            z += 0.008 * turret
    elif spec.kind == "alien":
        nose = np.exp(-((x / 0.015) ** 2 + ((y - 0.002) / 0.016) ** 2)) * front_mask
        z += 0.005 * nose

    # 3. Eye socket recesses so eyeballs + thick 3D eyelids sit cleanly proud
    eye_occ = np.zeros_like(x)
    for sx in (-1.0, 1.0):
        ex = sx * spec.eye_x
        ey = spec.eye_y
        d_eye = np.sqrt((x - ex) ** 2 + (y - ey) ** 2)
        sock = np.exp(-((d_eye / (spec.eye_r * 1.08)) ** 2)) * smoothstep(0.10, 0.52, ct)
        z -= (0.016 if spec.kind != "frog" else 0.012) * sock
        eye_occ = np.maximum(eye_occ, sock)

    # 4. Smooth stylized mouth slit + soft lip cushions
    # Snap both mouth corners to shared vertices. Blend back into the
    # cheeks beyond the ends of the slit instead of stepping at the seam.
    angle = math.asin(spec.mouth_half_w / spec.head_rx)
    mouth_ang = lons[np.argmin(np.abs(lons - angle))]
    in_mouth_lon = np.abs(theta) <= mouth_ang + 1e-8
    t_lon = np.clip(np.abs(theta) / mouth_ang, 0.0, 1.0)
    mouth_env = (np.cos(t_lon * math.pi * 0.5) ** 1.15) * in_mouth_lon.astype(np.float64)

    smile_curve = 0.006 * t_lon ** 2 * np.exp(-(np.maximum(0, np.abs(theta) - mouth_ang) / 0.25) ** 2)
    if spec.kind == "cat":
        smile_curve += 0.005 * np.exp(-(theta / 0.09) ** 2)
    row_idx = np.arange(n_rows)[:, None]
    dist_to_slit = np.minimum(np.abs(row_idx - split_row), np.abs(row_idx - (split_row + 1)))

    y += smile_curve * np.exp(-((dist_to_slit / 4.0) ** 2))
    lip_puff = np.exp(-(((dist_to_slit - 1.2) / 1.6) ** 2)) * mouth_env
    z += 0.0012 * lip_puff
    is_upper_half = row_idx <= split_row
    # The vertex tint carries the resting smile. Keep the lips nearly touching.
    y += np.where(is_upper_half, 0.00003, -0.00003) * (dist_to_slit == 0) * mouth_env

    # Vertex colors (sRGB)
    base = np.array(spec.skin_rgb, dtype=np.float32)[None, None, :]
    belly = np.array(spec.belly_rgb, dtype=np.float32)[None, None, :]
    blush = np.array(spec.blush_rgb, dtype=np.float32)[None, None, :]
    lip_c = np.array(spec.lip_rgb, dtype=np.float32)[None, None, :]

    col = np.broadcast_to(base, (n_rows, n_lon + 1, 3)).copy()

    belly_w = smoothstep(-0.005, -0.085, y) * smoothstep(0.0, 0.65, ct)
    if spec.kind == "cat":
        cat_muz = np.exp(-((x / 0.058) ** 2 + ((y - (spec.mouth_y + 0.012)) / 0.048) ** 2)) * front_mask
        belly_w = np.clip(belly_w * 0.85 + cat_muz * 0.96, 0.0, 1.0)
        # Three curved tabby stripes taper towards the brows.
        for offset in (-1, 0, 1):
            stripe_x = offset * (0.023 + 0.28 * (y - 0.075))
            stripe = np.exp(-((x - stripe_x) / 0.008) ** 2) * smoothstep(0.068 + 0.009 * abs(offset), 0.091, y)
            col += (np.array([0.72, 0.31, 0.09]) - col) * stripe[:, :, None]

    col += (belly - col) * (0.9 * belly_w[:, :, None])
    cheek_y = spec.eye_y - spec.eye_r - (0.012 if spec.kind != "cat" else 0.009)
    bx = np.abs(x) - spec.eye_x * 1.36
    by = y - cheek_y
    flush = np.exp(-((bx / 0.025) ** 2 + (by / 0.013) ** 2)) * smoothstep(0.1, 0.6, ct)
    col += (blush - col) * (0.86 * flush[:, :, None])

    col += (lip_c - col) * (0.16 * lip_puff[:, :, None])
    line = (dist_to_slit == 0) * smoothstep(mouth_ang + 0.025, mouth_ang - 0.025, np.abs(theta))
    col += (np.array([0.23, 0.095, 0.15]) - col) * line[:, :, None]

    # Very gentle AO (keep Mochi's cream chin bright and clean!)
    chin_ao_strength = 0.04 if spec.kind == "cat" else 0.08
    ao = 1.0 - 0.16 * eye_occ - chin_ao_strength * smoothstep(-0.080, -0.118, y)
    col = np.clip(col * ao[:, :, None], 0.0, 1.0)

    stride = n_lon + 1
    mouth_cols = [c for c in range(n_lon + 1) if abs(lons[c]) <= mouth_ang + 1e-8]
    c_start, c_end = mouth_cols[0], mouth_cols[-1]

    tris: List[List[int]] = []
    for r in range(n_rows - 1):
        for c in range(n_lon):
            if r == split_row and c_start <= c < c_end:
                continue
            a = r * stride + c
            b = a + 1
            d = (r + 1) * stride + c
            e = d + 1
            tris.append([a, d, b])
            tris.append([b, d, e])

    # Weld normals across split_row & split_row+1 everywhere OUTSIDE the mouth opening + back wrap seam!
    weld_pairs: List[Tuple[int, int]] = []
    for c in range(n_lon + 1):
        if c <= c_start or c >= c_end:
            weld_pairs.append((split_row * stride + c, (split_row + 1) * stride + c))
    for r in range(n_rows):
        weld_pairs.append((r * stride + 0, r * stride + n_lon))

    outer_pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    outer_col = col.reshape(-1, 3).astype(np.float32)

    idx_arr = np.array(tris, dtype=np.uint32).reshape(-1)
    # Verify outward winding on forehead triangle
    t_all = idx_arr.reshape(-1, 3)
    test_t = t_all[10 * n_lon * 2 + n_lon]
    p0, p1, p2 = outer_pos[test_t[0]], outer_pos[test_t[1]], outer_pos[test_t[2]]
    if np.dot(np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2)) < 0:
        t_all = t_all[:, [0, 2, 1]]
        idx_arr = t_all.reshape(-1)

    # The cavity inherits the exact deltas along the opening.
    def compute_face_morphs(pos_v: np.ndarray, is_lower_v: np.ndarray) -> np.ndarray:
        v_cnt = len(pos_v)
        m = np.zeros((v_cnt, 68, 3), dtype=np.float32)
        px = pos_v[:, 0]
        py = pos_v[:, 1]
        pz = pos_v[:, 2]
        front = smoothstep(-0.01, 0.045, pz)
        is_upper_v = 1.0 - is_lower_v

        mw = spec.mouth_half_w
        my = spec.mouth_y
        left_mask = smoothstep(-0.018, 0.018, px)
        right_mask = smoothstep(-0.018, 0.018, -px)

        # The jaw hinge influences the chin and both sides of the seam.
        # Only the lip opening is discontinuous, tapering to zero at the ends.
        hinge = smoothstep(my + 0.014, my - 0.047, py) * smoothstep(-0.055, 0.050, pz)
        aperture = np.maximum(0, 1 - (px / mw) ** 2) ** 0.75
        lip = np.exp(-((py - my) / 0.022) ** 2) * aperture * front
        lower_lip_rim = is_lower_v * lip
        upper_lip_rim = is_upper_v * lip
        jaw_w = 0.66 * hinge + is_lower_v * aperture * front * (1 - hinge)

        # 1. JawDrop, JawSideways, JawThrust
        m[:, IDX["JawDrop"], 1] = -0.042 * jaw_w
        m[:, IDX["JawDrop"], 2] = -0.006 * jaw_w
        m[:, IDX["JawSidewaysLeft"], 0] = 0.016 * jaw_w
        m[:, IDX["JawSidewaysRight"], 0] = -0.016 * jaw_w
        m[:, IDX["JawThrust"], 2] = 0.014 * jaw_w

        # Gently clear lower lip down when TongueOut is active so lower lip NEVER slices tongue!
        tongue_clear = lower_lip_rim * np.exp(-((px / (mw * 0.72)) ** 2))
        m[:, IDX["TongueOut"], 1] = -0.009 * tongue_clear
        m[:, IDX["TongueOut"], 2] = -0.004 * tongue_clear

        # 2. Smile (LipCornerPuller) — protect center snout/nose on Mochi cat!
        nose_protect = 1.0 - (0.85 * np.exp(-((px / 0.024) ** 2 + ((py - (my + 0.026)) / 0.020) ** 2)) if spec.kind == "cat" else 0.0)
        smile_l = np.exp(-(((px - mw * 0.88) / 0.029) ** 2 + ((py - my) / 0.034) ** 2)) * front * left_mask * nose_protect
        smile_r = np.exp(-(((px + mw * 0.88) / 0.029) ** 2 + ((py - my) / 0.034) ** 2)) * front * right_mask * nose_protect
        m[:, IDX["LipCornerPullerL"], 0] = 0.012 * smile_l
        m[:, IDX["LipCornerPullerL"], 1] = 0.015 * smile_l
        m[:, IDX["LipCornerPullerL"], 2] = -0.004 * smile_l
        m[:, IDX["LipCornerPullerR"], 0] = -0.012 * smile_r
        m[:, IDX["LipCornerPullerR"], 1] = 0.015 * smile_r
        m[:, IDX["LipCornerPullerR"], 2] = -0.004 * smile_r

        # 3. Frown (LipCornerDepressor)
        m[:, IDX["LipCornerDepressorL"], 1] = -0.015 * smile_l
        m[:, IDX["LipCornerDepressorR"], 1] = -0.015 * smile_r

        # 4. Dimpler & LipStretcher
        m[:, IDX["DimplerL"], 0] = 0.010 * smile_l
        m[:, IDX["DimplerL"], 2] = -0.008 * smile_l
        m[:, IDX["DimplerR"], 0] = -0.010 * smile_r
        m[:, IDX["DimplerR"], 2] = -0.008 * smile_r
        m[:, IDX["LipStretcherL"], 0] = 0.012 * smile_l
        m[:, IDX["LipStretcherR"], 0] = -0.012 * smile_r

        # 5. Pucker & Funneler
        mouth_all = np.exp(-((py - my) / 0.025) ** 2 - (px / (mw * 1.32)) ** 4) * front
        m[:, IDX["LipPuckerL"], 0] = -0.35 * px * mouth_all * left_mask
        m[:, IDX["LipPuckerL"], 2] = 0.020 * mouth_all * left_mask
        m[:, IDX["LipPuckerR"], 0] = -0.35 * px * mouth_all * right_mask
        m[:, IDX["LipPuckerR"], 2] = 0.020 * mouth_all * right_mask

        for key, mask, ydir in [
            ("LipFunnelerLT", upper_lip_rim * left_mask, 0.009),
            ("LipFunnelerRT", upper_lip_rim * right_mask, 0.009),
            ("LipFunnelerLB", lower_lip_rim * left_mask, -0.011),
            ("LipFunnelerRB", lower_lip_rim * right_mask, -0.011),
        ]:
            m[:, IDX[key], 0] = -0.20 * px * mask
            m[:, IDX[key], 1] = ydir * mask
            m[:, IDX[key], 2] = 0.016 * mask

        # 6. Upper/Lower lip raiser/depressor/pressor/suck
        snarl_protect = 1.0 - (0.65 * np.exp(-((px / 0.022) ** 2 + ((py - (my + 0.028)) / 0.018) ** 2)) if spec.kind == "cat" else 0.0)
        m[:, IDX["UpperLipRaiserL"], 1] = 0.020 * upper_lip_rim * left_mask * snarl_protect
        m[:, IDX["UpperLipRaiserL"], 2] = 0.004 * upper_lip_rim * left_mask * snarl_protect
        m[:, IDX["UpperLipRaiserR"], 1] = 0.020 * upper_lip_rim * right_mask * snarl_protect
        m[:, IDX["UpperLipRaiserR"], 2] = 0.004 * upper_lip_rim * right_mask * snarl_protect
        m[:, IDX["LowerLipDepressorL"], 1] = -0.016 * lower_lip_rim * left_mask
        m[:, IDX["LowerLipDepressorR"], 1] = -0.016 * lower_lip_rim * right_mask

        m[:, IDX["LipsToward"], 1] = 0.00003 * (lower_lip_rim - upper_lip_rim)
        m[:, IDX["LipPressorL"], 1] = (0.00003 * (lower_lip_rim - upper_lip_rim)) * left_mask - 0.007 * smile_l
        m[:, IDX["LipPressorR"], 1] = (0.00003 * (lower_lip_rim - upper_lip_rim)) * right_mask - 0.007 * smile_r
        # Roll pressed lips inward, with separate left/right compression and slight corner tension
        # so angry/tense pressed lips do not read as a smug smile.
        m[:, IDX["LipsToward"], 2] = 0.004 * lip
        for side, mask, sm in (("L", left_mask, smile_l), ("R", right_mask, smile_r)):
            m[:, IDX["LipPressor" + side], 2] = -0.006 * lip * mask
            m[:, IDX["LipTightener" + side], 0] = -0.22 * px * lip * mask
            m[:, IDX["LipTightener" + side], 1] = -0.011 * sm
            m[:, IDX["LipTightener" + side], 2] = -0.006 * mouth_all * mask

        m[:, IDX["LipSuckLT"], 2] = -0.010 * upper_lip_rim * left_mask
        m[:, IDX["LipSuckRT"], 2] = -0.010 * upper_lip_rim * right_mask
        m[:, IDX["LipSuckLB"], 2] = -0.010 * lower_lip_rim * left_mask
        m[:, IDX["LipSuckRB"], 2] = -0.010 * lower_lip_rim * right_mask

        m[:, IDX["MouthLeft"], 0] = 0.015 * mouth_all
        m[:, IDX["MouthRight"], 0] = -0.015 * mouth_all
        chin_m = smoothstep(my, my - 0.021, py) * np.exp(-((px / 0.048) ** 2 + ((py - (my - 0.032)) / 0.032) ** 2)) * front
        m[:, IDX["ChinRaiserB"], 1] = 0.016 * chin_m
        m[:, IDX["ChinRaiserB"], 2] = 0.005 * chin_m
        m[:, IDX["ChinRaiserT"], 1] = 0.007 * lip

        cp_l = np.exp(-(((px - spec.head_rx * 0.56) / 0.046) ** 2 + ((py - (my + 0.018)) / 0.044) ** 2)) * front
        cp_r = np.exp(-(((px + spec.head_rx * 0.56) / 0.046) ** 2 + ((py - (my + 0.018)) / 0.044) ** 2)) * front
        m[:, IDX["CheekPuffL"], 0] = 0.022 * cp_l
        m[:, IDX["CheekPuffL"], 2] = 0.018 * cp_l
        m[:, IDX["CheekPuffR"], 0] = -0.022 * cp_r
        m[:, IDX["CheekPuffR"], 2] = 0.018 * cp_r

        m[:, IDX["CheekSuckL"], 0] = -0.015 * cp_l
        m[:, IDX["CheekSuckL"], 2] = -0.011 * cp_l
        m[:, IDX["CheekSuckR"], 0] = 0.015 * cp_r
        m[:, IDX["CheekSuckR"], 2] = -0.011 * cp_r

        cr_l = np.exp(-(((px - spec.eye_x * 1.08) / 0.042) ** 2 + ((py - (spec.eye_y - 0.040)) / 0.032) ** 2)) * front
        cr_r = np.exp(-(((px + spec.eye_x * 1.08) / 0.042) ** 2 + ((py - (spec.eye_y - 0.040)) / 0.032) ** 2)) * front
        m[:, IDX["CheekRaiserL"], 1] = 0.012 * cr_l
        m[:, IDX["CheekRaiserL"], 2] = 0.007 * cr_l
        m[:, IDX["CheekRaiserR"], 1] = 0.012 * cr_r
        m[:, IDX["CheekRaiserR"], 2] = 0.007 * cr_r

        nw_l = np.exp(-(((px - 0.018) / 0.024) ** 2 + ((py - (my + 0.042)) / 0.022) ** 2)) * front
        nw_r = np.exp(-(((px + 0.018) / 0.024) ** 2 + ((py - (my + 0.042)) / 0.022) ** 2)) * front
        m[:, IDX["NoseWrinklerL"], 1] = 0.018 * nw_l
        m[:, IDX["NoseWrinklerL"], 2] = 0.005 * nw_l
        m[:, IDX["NoseWrinklerR"], 1] = 0.018 * nw_r
        m[:, IDX["NoseWrinklerR"], 2] = 0.005 * nw_r

        # Subtle glabella/brow-bridge furrow pull when angry
        glab_l = np.exp(-(((px - spec.eye_x * 0.42) / 0.030) ** 2 + ((py - (spec.eye_y + spec.eye_r * 0.85)) / 0.028) ** 2)) * front * left_mask
        glab_r = np.exp(-(((px + spec.eye_x * 0.42) / 0.030) ** 2 + ((py - (spec.eye_y + spec.eye_r * 0.85)) / 0.028) ** 2)) * front * right_mask
        m[:, IDX["BrowLowererL"], 0] = -0.003 * glab_l
        m[:, IDX["BrowLowererL"], 1] = -0.005 * glab_l
        m[:, IDX["BrowLowererL"], 2] = 0.003 * glab_l
        m[:, IDX["BrowLowererR"], 0] = 0.003 * glab_r
        m[:, IDX["BrowLowererR"], 1] = -0.005 * glab_r
        m[:, IDX["BrowLowererR"], 2] = 0.003 * glab_r

        return m

    outer_rows = np.repeat(np.arange(n_rows), n_lon + 1)
    outer_is_lower = (outer_rows > split_row).astype(np.float64)
    outer_morphs = compute_face_morphs(outer_pos, outer_is_lower)

    # The two latitude rows coincide outside the lips. Match their
    # deformation too, including the two commissures of the oral cavity.
    for a, b in weld_pairs:
        outer_morphs[a] = outer_morphs[b] = 0.5 * (outer_morphs[a] + outer_morphs[b])

    # === BUILD ENCLOSED DOUBLE-SIDED DARK INNER MOUTH CAVITY (ZERO NECK/CORNER GAPS!) ===
    upper_ring_idx = [split_row * stride + c for c in range(c_start, c_end + 1)]
    lower_ring_idx = [(split_row + 1) * stride + c for c in range(c_end, c_start - 1, -1)]
    boundary_idx = upper_ring_idx + lower_ring_idx[1:-1]
    n_ring = len(boundary_idx)
    ring0 = outer_pos[boundary_idx]
    ring0_morph = outer_morphs[boundary_idx]  # Exact matching boundary motion -> ZERO corner slits!

    cav_pos_list = [ring0]
    cav_col_list = [np.tile(np.array([0.24, 0.06, 0.09], dtype=np.float32), (n_ring, 1))]
    cav_morph_list = [ring0_morph]

    for depth, xy_scale, m_scale, shade in [
        (0.014, 1.02, 0.72, 0.16),
        (0.036, 0.92, 0.35, 0.10),
        (0.058, 0.62, 0.12, 0.07),
    ]:
        p = ring0.copy()
        p[:, 0] *= xy_scale
        p[:, 1] = spec.mouth_y + (p[:, 1] - spec.mouth_y) * xy_scale
        p[:, 2] -= depth
        cav_pos_list.append(p)
        cav_col_list.append(np.tile(np.array([shade, shade * 0.24, shade * 0.36], dtype=np.float32), (n_ring, 1)))
        cav_morph_list.append(ring0_morph * m_scale)

    back_cap = np.array([[0.0, spec.mouth_y, float(np.mean(ring0[:, 2])) - 0.068]], dtype=np.float32)
    cav_pos_list.append(back_cap)
    cav_col_list.append(np.array([[0.05, 0.015, 0.025]], dtype=np.float32))
    cav_morph_list.append(np.zeros((1, 68, 3), dtype=np.float32))

    cav_pos = np.concatenate(cav_pos_list, axis=0).astype(np.float32)
    cav_col = np.concatenate(cav_col_list, axis=0).astype(np.float32)
    cav_morph = np.concatenate(cav_morph_list, axis=0).astype(np.float32)

    cav_tris: List[List[int]] = []
    for k in range(3):
        b0 = k * n_ring
        b1 = (k + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            cav_tris.append([b0 + j, b0 + jn, b1 + j])
            cav_tris.append([b0 + jn, b1 + jn, b1 + j])
    cap_v = 4 * n_ring
    b_last = 3 * n_ring
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        cav_tris.append([b_last + j, b_last + jn, cap_v])
    cav_idx = np.array(cav_tris, dtype=np.uint32).reshape(-1)

    return outer_pos, idx_arr, outer_col, outer_morphs, weld_pairs, (cav_pos, cav_idx, cav_col, cav_morph)


def build_eyelids(spec: CharacterSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep each lid on meridians parallel to the YZ plane.
    Corresponding upper and lower vertices keep the same X as they close.
    Leave radial clearance for the straight chord of a half blink.
    """
    pos_all, idx_all, col_all, morph_all = [], [], [], []
    v_off = 0
    n_u, n_v = 40, 14
    u = np.linspace(-1.57, 1.57, n_u + 1)[:, None]
    t = np.linspace(0, 1, n_v - 1)[None, :]
    skin = np.array(spec.skin_rgb)
    lash = np.array(spec.brow_rgb) * 0.32 + np.array([0.05, 0.03, 0.055])
    for side, sx in (("L", 1.0), ("R", -1.0)):
        cx, cy, cz = sx * spec.eye_x, spec.eye_y, spec.eye_z
        for is_upper in (True, False):
            radius = spec.eye_r * (1.145 if is_upper else 1.087)
            sign = 1 if is_upper else -1

            def eval_lid(edge: float | np.ndarray) -> np.ndarray:
                angle = np.deg2rad(sign * 107 * (1 - t) + edge * t)
                arc = radius * np.cos(u)
                x = np.broadcast_to(cx + spec.eye_r * 1.06 * np.sin(u), (n_u + 1, n_v - 1))
                y = cy + arc * np.sin(angle)
                z = cz + arc * (np.cos(angle) + (0.023 if is_upper else 0) * t ** 3)
                shell = np.stack([x, y, z], axis=-1)
                # Return the rim into the globe to close the gap at oblique angles.
                center = np.array([cx, cy, cz])
                inset = center + (shell[:, -1:] - center) * 0.86
                roll = shell[:, -1:].copy()
                roll[:, :, 1] -= sign * 0.0016 * np.cos(u)
                return np.concatenate([shell, roll, inset], axis=1).reshape(-1, 3)

            rest = 54 if is_upper else -54
            p_rest = eval_lid(rest)
            v_cnt = len(p_rest)
            morph = np.zeros((v_cnt, 68, 3), dtype=np.float32)
            # Inner corner (toward nose bridge) has -sx * sin(u) > 0:
            # L (sx=+1): u<0 is inner; R (sx=-1): u>0 is inner.
            inner_w = np.clip(-sx * np.sin(u) * 0.55 + 0.5, 0.0, 1.0)
            edges = {
                "EyesClosed": (1 if is_upper else 2) - 20 * np.sin(u) ** 2,
                "LidTightener": (28 - 17 * inner_w) if is_upper else (-16 + 4 * np.cos(u)),
                "BrowLowerer": (rest - (32.0 * inner_w + 4.0)) if is_upper else (rest + 7.0 * (0.35 + 0.65 * inner_w)),
                "EyesLookUp": rest + (12 if is_upper else 6),
                "EyesLookDown": rest - (22 if is_upper else 8),
                "EyesLookLeft": rest + 6 * sign * np.sin(u),
                "EyesLookRight": rest - 6 * sign * np.sin(u),
            }
            if is_upper:
                edges["UpperLidRaiser"] = 69
            for name, edge in edges.items():
                morph[:, IDX[name + side]] = eval_lid(edge) - p_rest

            rim = np.broadcast_to(np.append(t ** 6, [1, 1]), (n_u + 1, n_v + 1)).reshape(-1, 1)
            # Taper the liner into the corners instead of leaving square ends.
            rim = rim * np.repeat(np.cos(u) ** 0.5, n_v + 1).reshape(-1, 1)
            col = skin + ((lash if is_upper else skin * 0.94) - skin) * rim

            stride = n_v + 1
            tris = []
            # Consistent winding through the return strip. Its normals are
            # perpendicular to the radius, so a radial sign test is unstable.
            for iu in range(n_u):
                for iv in range(n_v):
                    a = iu * stride + iv
                    b = a + stride
                    tris.extend([[a, a + 1, b], [b, a + 1, b + 1]])
            idx = np.array(tris, dtype=np.uint32)
            if not is_upper:
                idx = idx[:, [0, 2, 1]]

            pos_all.append(p_rest.astype(np.float32))
            idx_all.append(idx.reshape(-1) + v_off)
            col_all.append(col.astype(np.float32))
            morph_all.append(morph)
            v_off += v_cnt

    return (
        np.concatenate(pos_all, axis=0),
        np.concatenate(idx_all, axis=0),
        np.concatenate(col_all, axis=0),
        np.concatenate(morph_all, axis=0),
    )


def build_eyebrows(spec: CharacterSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_all, idx_all, col_all, morph_all = [], [], [], []
    v_off = 0
    brow_col = np.array(spec.brow_rgb, dtype=np.float32)

    for side, sx in (("L", 1.0), ("R", -1.0)):
        t = np.linspace(0.0, 1.0, 22)
        ex = spec.eye_x
        ey = spec.eye_y + spec.eye_r + (0.012 if spec.kind != "frog" else 0.008)
        ez = spec.eye_z + spec.eye_r * 0.32

        xs = sx * (ex - 0.018 + t * 0.036)
        ys = ey + 0.005 * np.sin(t * math.pi) - 0.002 * t
        zs = ez - 0.014 * ((t - 0.35) ** 2)
        centers = np.stack([xs, ys, zs], axis=-1)
        radii = (0.0055 if spec.kind == "monster" else 0.0042) * np.sin(t * math.pi).clip(0.001) ** 0.42

        pos, idx = make_tube(centers, radii, n_seg=14, cap_start=True, cap_end=True)
        v_cnt = len(pos)
        morph = np.zeros((v_cnt, 68, 3), dtype=np.float32)

        lx = np.abs(pos[:, 0])
        u = np.clip((lx - (ex - 0.018)) / 0.036, 0.0, 1.0)
        w_in = 1.0 - u
        w_out = u

        morph[:, IDX[f"InnerBrowRaiser{side}"], 1] = 0.015 * (w_in ** 0.8)
        morph[:, IDX[f"InnerBrowRaiser{side}"], 0] = -sx * 0.004 * w_in
        morph[:, IDX[f"OuterBrowRaiser{side}"], 1] = 0.016 * (w_out ** 0.8)
        # Steep angry V-slant with enough forward Z clearance to stay in front of
        # every avatar's upper eyelid dome (including Ribbit's bulging frog eyes).
        drop_in = 0.028 if spec.kind != "frog" else 0.026
        drop_out = 0.004
        pull_in = 0.010
        lid_r = spec.eye_r * 1.145
        in_x_t = 0.018 + pull_in
        in_y_t = max(0.0, (ey - spec.eye_y) - drop_in)
        lid_z_in = math.sqrt(max(0.0, (lid_r * 1.04) ** 2 - in_x_t ** 2 - in_y_t ** 2))
        z_clear_in = max(0.010, lid_z_in + 0.004 - (ez - spec.eye_z))
        if spec.kind == "frog":
            z_clear_in = max(z_clear_in, 0.020)
        z_clear_out = 0.008 if spec.kind == "frog" else 0.004
        morph[:, IDX[f"BrowLowerer{side}"], 1] = -(drop_in * w_in + drop_out * w_out)
        morph[:, IDX[f"BrowLowerer{side}"], 0] = -sx * pull_in * w_in
        morph[:, IDX[f"BrowLowerer{side}"], 2] = z_clear_in * w_in + z_clear_out * w_out

        pos_all.append(pos)
        idx_all.append(idx + v_off)
        col_all.append(np.tile(brow_col[None, :], (v_cnt, 1)))
        morph_all.append(morph)
        v_off += v_cnt

    return (
        np.concatenate(pos_all, axis=0),
        np.concatenate(idx_all, axis=0),
        np.concatenate(col_all, axis=0),
        np.concatenate(morph_all, axis=0),
    )


def build_teeth(spec: CharacterSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_all, idx_all, col_all, morph_all = [], [], [], []
    v_off = 0
    tooth_col = np.array([0.98, 0.97, 0.93], dtype=np.float32)

    mouth_z = spec.head_rz * 0.80
    my = spec.mouth_y

    def add_tooth(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, is_lower: bool) -> None:
        nonlocal v_off
        p, _, idx = make_sphere(12, 16, radius=(rx, ry, rz), center=(cx, cy, cz))
        if spec.buck_teeth:
            unit = (p - [cx, cy, cz]) / [rx, ry, rz]
            p = [cx, cy, cz] + [rx, ry, rz] * np.sign(unit) * np.abs(unit) ** 0.6
        v_cnt = len(p)
        morph = np.zeros((v_cnt, 68, 3), dtype=np.float32)
        if is_lower:
            morph[:, IDX["JawDrop"], 1] = -0.040
            morph[:, IDX["JawDrop"], 2] = -0.006
            morph[:, IDX["TongueOut"], 1] = -0.015
            morph[:, IDX["JawSidewaysLeft"], 0] = 0.015
            morph[:, IDX["JawSidewaysRight"], 0] = -0.015
            morph[:, IDX["JawThrust"], 2] = 0.013
        pos_all.append(p)
        idx_all.append(idx + v_off)
        col_all.append(np.tile(tooth_col[None, :], (v_cnt, 1)))
        morph_all.append(morph)
        v_off += v_cnt

    if spec.buck_teeth:
        for sx in (-1.0, 1.0):
            add_tooth(sx * 0.007, my + 0.003, mouth_z, 0.0068, 0.011, 0.005, False)
    elif spec.cat_fangs:
        # Tiny upper incisors + crisp pointed kitty fangs!
        for tx in (-0.0055, 0.0055):
            add_tooth(tx, my + 0.0065, mouth_z - 0.008, 0.0048, 0.0048, 0.0042, False)
        for sx in (-1.0, 1.0):
            # Sleek pointed cartoon cat fang
            t = np.linspace(0.0, 1.0, 10)
            pts = np.stack([np.full_like(t, sx * 0.016), my + 0.009 - 0.014 * t, np.full_like(t, mouth_z - 0.007)], axis=-1)
            rads = 0.0046 * (1.0 - 0.88 * (t ** 1.1)) + 0.0006
            p, idx = make_tube(pts, rads, n_seg=12)
            morph = np.zeros((len(p), 68, 3), dtype=np.float32)
            pos_all.append(p.astype(np.float32))
            idx_all.append(idx + v_off)
            col_all.append(np.tile(tooth_col[None, :], (len(p), 1)))
            morph_all.append(morph)
            v_off += len(p)
        for tx in (-0.010, 0.0, 0.010):
            add_tooth(tx, my - 0.009, mouth_z - 0.013, 0.0046, 0.0050, 0.0042, True)
    else:
        # A single rounded upper arch reads cleanly at phone sizes.
        add_tooth(0, my + 0.006, mouth_z - 0.006, spec.mouth_half_w * 0.58, 0.010, 0.007, False)

    return (
        np.concatenate(pos_all, axis=0),
        np.concatenate(idx_all, axis=0),
        np.concatenate(col_all, axis=0),
        np.concatenate(morph_all, axis=0),
    )


def build_tongue(spec: CharacterSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Plump glossy 3D cartoon tongue tucked neatly INSIDE the mouth at rest (zero neutral peeking!),
    gliding cleanly OVER the lower lip on `TongueOut` without ever being sliced by the lower lip!
    """
    base_z = spec.head_rz * 0.38
    my = spec.mouth_y - 0.004
    rx = 0.017 if spec.kind == "frog" else 0.020
    rz = 0.032 if spec.kind == "frog" else 0.026
    p, _, idx = make_sphere(16, 22, radius=(rx, 0.0075, rz), center=(0.0, my, base_z))
    top = np.clip((p[:, 1] - my) / 0.0075, 0.0, 1.0)
    groove = np.exp(-((p[:, 0] / 0.005) ** 2)) * top
    p[:, 1] -= 0.0020 * groove

    u = np.clip((p[:, 2] - (base_z - rz)) / (2.0 * rz), 0.0, 1.0)
    v_cnt = len(p)
    morph = np.zeros((v_cnt, 68, 3), dtype=np.float32)

    # Frog gets a hilarious extra-long stretchy tongue!
    if spec.kind == "frog":
        # Slide out AND stretch tip forward + arch cleanly over lower lip
        morph[:, IDX["TongueOut"], 2] = 0.052 + 0.056 * u
        morph[:, IDX["TongueOut"], 1] = 0.005 - 0.023 * (u ** 2.2)
    else:
        # Glide cleanly above the lowered lower lip, then droop playfully at the tip!
        morph[:, IDX["TongueOut"], 2] = 0.044 + 0.034 * u
        morph[:, IDX["TongueOut"], 1] = 0.003 - 0.009 * (u ** 2.0)

    # Keep the tongue at the floor of the cavity on wide vowels.
    morph[:, IDX["JawDrop"], 1] = -0.020 * (0.45 + 0.55 * u)

    tip = u ** 1.3
    morph[:, IDX["TongueLeft"], 0] = 0.026 * tip
    morph[:, IDX["TongueRight"], 0] = -0.026 * tip
    morph[:, IDX["TongueUp"], 1] = 0.024 * tip
    morph[:, IDX["TongueUp"], 2] = -0.005 * tip
    morph[:, IDX["TongueDown"], 1] = -0.022 * tip

    t_col = np.array(spec.tongue_rgb, dtype=np.float32)[None, :] * (0.72 + 0.28 * u[:, None])
    return p.astype(np.float32), idx, t_col.astype(np.float32), morph


def build_accents(spec: CharacterSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    pos_all, idx_all, col_all = [], [], []
    v_off = 0

    def push(p: np.ndarray, idx: np.ndarray, rgb: Tuple[float, float, float] | np.ndarray) -> None:
        nonlocal v_off
        c = np.tile(np.array(rgb, dtype=np.float32)[None, :], (len(p), 1)) if not isinstance(rgb, np.ndarray) else rgb.astype(np.float32)
        pos_all.append(p.astype(np.float32))
        idx_all.append(idx.astype(np.uint32) + v_off)
        col_all.append(c)
        v_off += len(p)

    metal_prop: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    # Thin oval markings follow the curvature of the forehead. Use geometry
    # for crisp edges at close range, without increasing the head resolution.
    if spec.kind in ("monster", "alien"):
        if spec.kind == "monster":
            spots = [(0.013, 0.092, 0.009), (-0.009, 0.085, 0.006), (0.007, 0.075, 0.004)]
            color = (0.19, 0.70, 0.65)
        else:
            spots = [(0, 0.085, 0.008), (0.019, 0.079, 0.004), (-0.019, 0.079, 0.004)]
            color = (0.77, 0.98, 1)
        for fx, fy, radius in spots:
            p, _, idx = make_sphere(10, 24, (radius, radius, 0.0016), (fx, fy, 0))
            ny = p[:, 1] / spec.head_ry
            nx = p[:, 0] / (spec.head_rx * (1 - spec.pear_factor * ny * 0.40))
            p[:, 2] += spec.head_rz * np.sqrt(1 - nx ** 2 - ny ** 2) - 0.0007
            push(p, idx, color)

    if spec.kind == "monster":
        for sx in (-1.0, 1.0):
            t = np.linspace(0.0, 1.0, 26)
            hx = sx * (0.053 + 0.024 * np.sin(t * math.pi * 0.72) - 0.008 * t * t)
            hy = 0.098 + 0.058 * t - 0.010 * t * t
            hz = 0.008 + 0.018 * np.sin(t * math.pi * 0.6)
            radii = 0.021 * np.sqrt(1.001 - t ** 1.28)
            p, idx = make_tube(np.stack([hx, hy, hz], axis=-1), radii, n_seg=20)
            stripe = 0.88 + 0.095 * np.sin(p[:, 1] * 320.0)
            c = np.stack([0.96 * stripe, 0.90 * stripe, 0.74 * stripe], axis=-1)
            push(p, idx, c)

        for sx in (-1.0, 1.0):
            p, _, idx = make_sphere(14, 18, radius=(0.024, 0.026, 0.014), center=(sx * 0.114, 0.006, -0.006))
            push(p, idx, (0.24, 0.72, 0.65))
            p2, _, idx2 = make_sphere(12, 14, radius=(0.013, 0.015, 0.008), center=(sx * 0.117, 0.006, 0.003))
            push(p2, idx2, (0.94, 0.58, 0.62))

        for off_x, lean_x, h_top in ((-0.012, -0.016, 0.155), (0.0, 0.006, 0.164), (0.014, 0.022, 0.152)):
            t = np.linspace(0.0, 1.0, 10)
            pts = np.stack([off_x + lean_x * t * t, 0.114 + (h_top - 0.114) * t, 0.018 + 0.012 * np.sin(t * math.pi)], axis=-1)
            rad = 0.014 * (1.001 - t) ** 0.5
            p, idx = make_tube(pts, rad, n_seg=12)
            push(p, idx, (0.14, 0.56, 0.52))

    elif spec.kind == "frog":
        for sx in (-1.0, 1.0):
            p, _, idx = make_sphere(8, 10, radius=(0.0055, 0.004, 0.0035), center=(sx * 0.018, 0.016, 0.109))
            push(p, idx, (0.16, 0.36, 0.12))

        m_pos, m_idx, m_col = [], [], []
        mv = 0
        # Lift crown slightly so left eyebrow never touches crown rim!
        tilt = math.radians(-14.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        c_cx, c_cy, c_cz = 0.008, 0.104, 0.004

        def xf_crown(pts: np.ndarray) -> np.ndarray:
            rx = pts[:, 0] * ct - pts[:, 1] * st + c_cx
            ry = pts[:, 0] * st + pts[:, 1] * ct + c_cy
            rz = pts[:, 2] + c_cz
            return np.stack([rx, ry, rz], axis=-1)

        band_r = 0.035
        p, idx = make_torus(band_r, 0.0085, (0.0, 0.0, 0.0), n_major=36, n_minor=14)
        m_pos.append(xf_crown(p))
        m_idx.append(idx + mv)
        m_col.append(np.tile(np.array([0.98, 0.78, 0.18], dtype=np.float32), (len(p), 1)))
        mv += len(p)

        for k in range(5):
            a = k * (2.0 * math.pi / 5.0) + math.pi * 0.5
            t = np.linspace(0.0, 1.0, 8)
            sp_pts = np.stack(
                [band_r * (1.0 + 0.15 * t) * np.cos(a), 0.004 + 0.036 * t, band_r * (1.0 + 0.15 * t) * np.sin(a)],
                axis=-1,
            )
            p, idx = make_tube(sp_pts, 0.0082 * (1.0 - 0.72 * t) + 0.002, n_seg=12)
            m_pos.append(xf_crown(p))
            m_idx.append(idx + mv)
            m_col.append(np.tile(np.array([0.99, 0.82, 0.22], dtype=np.float32), (len(p), 1)))
            mv += len(p)

            tip = np.array([band_r * 1.15 * math.cos(a), 0.042, band_r * 1.15 * math.sin(a)])
            p_b, _, idx_b = make_sphere(10, 12, radius=(0.0058, 0.0058, 0.0058), center=tuple(tip))
            m_pos.append(xf_crown(p_b))
            m_idx.append(idx_b + mv)
            m_col.append(np.tile(np.array([1.0, 0.90, 0.40], dtype=np.float32), (len(p_b), 1)))
            mv += len(p_b)

        p_g, _, idx_g = make_sphere(10, 12, radius=(0.0075, 0.009, 0.0055), center=(0.0, 0.008, band_r + 0.007))
        m_pos.append(xf_crown(p_g))
        m_idx.append(idx_g + mv)
        m_col.append(np.tile(np.array([0.94, 0.12, 0.24], dtype=np.float32), (len(p_g), 1)))
        mv += len(p_g)

        metal_prop = (
            np.concatenate(m_pos, axis=0).astype(np.float32),
            np.concatenate(m_idx, axis=0).astype(np.uint32),
            np.concatenate(m_col, axis=0).astype(np.float32),
        )

    elif spec.kind == "cat":
        # Smoothly seated plump stylized cat ears (zero outer overhang notch!)
        for sx in (-1.0, 1.0):
            t = np.linspace(0.0, 1.0, 16)
            ex = sx * (0.058 + 0.042 * t)
            ey = 0.068 + 0.080 * t
            ez = -0.006 + 0.008 * t
            rad = 0.039 * (1.001 - t) ** 0.66
            p, idx = make_tube(np.stack([ex, ey, ez], axis=-1), rad, n_seg=26)
            p[:, 2] = (p[:, 2] - ez[0]) * 0.62 + ez[0]
            push(p, idx, (0.94, 0.58, 0.24))

            rad_in = 0.024 * (1.001 - t) ** 0.66
            p2, idx2 = make_tube(np.stack([ex * 0.99, ey - 0.012, ez + 0.015], axis=-1), rad_in, n_seg=22)
            p2[:, 2] = (p2[:, 2] - (ez[0] + 0.012)) * 0.44 + (ez[0] + 0.012)
            push(p2, idx2, (0.98, 0.64, 0.70))

        # Cute pink triangle button nose placed proudly forward so smiling NEVER buries it!
        p_n, _, idx_n = make_sphere(14, 18, radius=(0.011, 0.007, 0.009), center=(0.0, -0.017, 0.118))
        bot = np.clip((-0.017 - p_n[:, 1]) / 0.007, 0.0, 1.0)
        p_n[:, 0] *= 1.0 - 0.48 * bot
        push(p_n, idx_n, (0.85, 0.32, 0.41))

        # Crisp proud cartoon whiskers starting clearly outside the muzzle (zero cheek clipping!)
        for sx in (-1.0, 1.0):
            for wy, slope in ((-0.030, 0.11), (-0.038, 0.0), (-0.046, -0.15)):
                t = np.linspace(0.0, 1.0, 8)
                wx = sx * (0.043 + 0.066 * t)
                wy_pts = wy + slope * 0.048 * t - 0.005 * t * t
                wz = 0.110 - 0.010 * t
                p, idx = make_tube(np.stack([wx, wy_pts, wz], axis=-1), np.full(len(t), 0.0014) * (1 - 0.78 * t), n_seg=10)
                push(p, idx, (0.34, 0.22, 0.15))

    elif spec.kind == "alien":
        m_pos, m_idx, m_col = [], [], []
        mv = 0
        for sx in (-1.0, 1.0):
            t = np.linspace(0.0, 1.0, 16)
            ax = sx * (0.040 + 0.038 * t + 0.010 * np.sin(t * math.pi))
            ay = 0.110 + 0.068 * t - 0.010 * (t ** 2)
            az = 0.002 + 0.016 * np.sin(t * math.pi * 0.8)
            p, idx = make_tube(np.stack([ax, ay, az], axis=-1), 0.0065 * (1.0 - 0.35 * t), n_seg=14)
            push(p, idx, (0.50, 0.34, 0.84))

            p_b, _, idx_b = make_sphere(14, 18, radius=(0.019, 0.019, 0.019), center=(float(ax[-1]), float(ay[-1]), float(az[-1])))
            m_pos.append(p_b)
            m_idx.append(idx_b + mv)
            m_col.append(np.tile(np.array([0.28, 0.96, 1.0], dtype=np.float32), (len(p_b), 1)))
            mv += len(p_b)

        for sx in (-1.0, 1.0):
            t = np.linspace(0.0, 1.0, 12)
            ex = sx * (0.100 + 0.040 * t)
            ey = 0.010 + 0.022 * t
            ez = -0.008 - 0.010 * t
            p, idx = make_tube(np.stack([ex, ey, ez], axis=-1), 0.021 * (1.001 - t) ** 0.62, n_seg=16)
            push(p, idx, (0.56, 0.40, 0.88))

        metal_prop = (
            np.concatenate(m_pos, axis=0).astype(np.float32),
            np.concatenate(m_idx, axis=0).astype(np.uint32),
            np.concatenate(m_col, axis=0).astype(np.float32),
        )

    pos = np.concatenate(pos_all, axis=0)
    idx = np.concatenate(idx_all, axis=0)
    col = np.concatenate(col_all, axis=0)
    morph = np.zeros((len(pos), 68, 3), dtype=np.float32)

    if spec.kind in ("frog", "cat"):
        # Carry the nostrils and nose button with the muzzle.
        on_nose = (pos[:, 2] > 0.10) & (np.abs(pos[:, 0]) < 0.03)
        for side, sx in (("L", 1), ("R", -1)):
            weight = smoothstep(-0.015, 0.015, sx * pos[:, 0]) * on_nose
            morph[:, IDX["NoseWrinkler" + side], 1] = 0.008 * weight
            morph[:, IDX["NoseWrinkler" + side], 2] = 0.003 * weight

    if spec.kind == "cat":
        # The whiskers follow the cheek pads as they puff or lift.
        for side, sx in (("L", 1), ("R", -1)):
            whisker = (pos[:, 1] < -0.025) & (sx * pos[:, 0] > 0.035)
            morph[whisker, IDX["CheekRaiser" + side], 1] = 0.008
            morph[whisker, IDX["CheekPuff" + side], 0] = sx * 0.014
            morph[whisker, IDX["CheekPuff" + side], 2] = 0.016

    return pos, idx, col, morph, metal_prop


def build_torso_and_neck(spec: CharacterSpec) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    p_body, _, i_body = make_sphere(22, 32, radius=(0.165, 0.115, 0.105), center=(0.0, 1.24, -0.008))
    # Join the two ends of each ring to remove the shading seam.
    i_body[i_body % 33 == 32] -= 32
    c_body = np.tile(np.array(spec.collar_rgb, dtype=np.float32), (len(p_body), 1))

    # Seamless closed torus collar (zero crease artifact!)
    p_col, i_col = make_torus(0.072, 0.021, (0.0, 1.344, -0.004), n_major=42, n_minor=16, dip_front=0.007)
    c_col = np.tile(np.array(spec.collar_trim_rgb, dtype=np.float32), (len(p_col), 1))

    t_pos = [p_body, p_col]
    t_idx = [i_body, i_col + len(p_body)]
    t_col = [c_body, c_col]
    tv = len(p_body) + len(p_col)

    def detail(p, idx, color):
        nonlocal tv
        t_pos.append(p)
        t_idx.append(idx + tv)
        t_col.append(np.tile(color, (len(p), 1)))
        tv += len(p)

    if spec.kind == "cat":
        # Golden jingle bell hanging cleanly on Mochi's red collar!
        p_bell, _, i_bell = make_sphere(14, 18, radius=(0.020, 0.020, 0.020), center=(0.0, 1.320, 0.082))
        t_pos.append(p_bell)
        t_idx.append(i_bell + tv)
        t_col.append(np.tile(np.array([0.99, 0.82, 0.18], dtype=np.float32), (len(p_bell), 1)))
        tv += len(p_bell)
        detail(*make_torus(0.0195, 0.0018, (0, 1.321, 0.082)), (1, 0.69, 0.13))
        p, _, idx = make_sphere(10, 12, (0.003, 0.003, 0.001), (0, 1.315, 0.101))
        detail(p, idx, (0.41, 0.18, 0.05))
    elif spec.kind == "frog":
        for sx in (-1, 1):
            p, _, idx = make_sphere(14, 22, (0.027, 0.019, 0.013), (sx * 0.026, 1.32, 0.083))
            p[:, 1] += (sx * p[:, 0] - 0.026) * 0.12
            detail(p, idx, (0.86, 0.13, 0.32))
        p, _, idx = make_sphere(16, 20, (0.014, 0.014, 0.012), (0, 1.32, 0.094))
        detail(p, idx, (1.0, 0.72, 0.15))
    elif spec.kind == "monster":
        for sx in (-1.0, 1.0):
            t = np.linspace(0.0, 1.0, 8)
            pts = np.stack([sx * (0.022 + 0.006 * np.sin(t * math.pi)), 1.33 - 0.056 * t, 0.076 + 0.012 * t], axis=-1)
            p_s, i_s = make_tube(pts, np.full(len(t), 0.0052), n_seg=10)
            t_pos.append(p_s)
            t_idx.append(i_s + tv)
            t_col.append(np.tile(np.array([0.96, 0.84, 0.42], dtype=np.float32), (len(p_s), 1)))
            tv += len(p_s)
            p, _, idx = make_sphere(10, 12, (0.006, 0.009, 0.006), tuple(pts[-1]))
            detail(p, idx, (0.99, 0.53, 0.14))
    elif spec.kind == "alien":
        # Cute retro chest badge on Zorp's white spacesuit!
        p_b, _, i_b = make_sphere(12, 16, radius=(0.028, 0.016, 0.008), center=(0.0, 1.298, 0.090))
        t_pos.append(p_b)
        t_idx.append(i_b + tv)
        t_col.append(np.tile(np.array([0.16, 0.78, 0.96], dtype=np.float32), (len(p_b), 1)))
        tv += len(p_b)
        for k, tint in enumerate(((1, 0.34, 0.24), (1, 0.83, 0.27), (0.57, 1, 0.91))):
            p, _, idx = make_sphere(10, 12, (0.004, 0.004, 0.004), ((k - 1) * 0.012, 1.298, 0.098))
            detail(p, idx, tint)

    torso = (
        np.concatenate(t_pos, axis=0).astype(np.float32),
        np.concatenate(t_idx, axis=0).astype(np.uint32),
        srgb_to_linear(np.concatenate(t_col, axis=0).astype(np.float32)),
    )

    # Keep neck top strictly below mouth cavity (world y = 1.38 + 0.012 = 1.392) so it NEVER pokes into open mouth!
    t = np.linspace(0.0, 1.0, 10)
    pts = np.stack([np.zeros_like(t), -0.075 + 0.095 * t, np.full_like(t, -0.008)], axis=-1)
    rads = 0.044 * (1.0 - 0.14 * t)
    p_n, i_n = make_tube(pts, rads, n_seg=22)
    neck_rgb = np.array(spec.skin_rgb, dtype=np.float32) * 0.86
    c_n = srgb_to_linear(np.tile(neck_rgb[None, :], (len(p_n), 1)))
    neck = (p_n.astype(np.float32), i_n.astype(np.uint32), c_n.astype(np.float32))
    return torso, neck


class GlbWriter:
    def __init__(self) -> None:
        self.bin_chunks: List[bytes] = []
        self.bin_len = 0
        self.buffer_views: List[dict] = []
        self.accessors: List[dict] = []
        self.images: List[dict] = []
        self.samplers: List[dict] = []
        self.textures: List[dict] = []
        self.materials: List[dict] = []
        self.meshes: List[dict] = []
        self.nodes: List[dict] = []
        self.extensions: List[str] = []

    def _append_bytes(self, raw: bytes, target: Optional[int] = None) -> int:
        pad = (4 - (self.bin_len % 4)) % 4
        if pad:
            self.bin_chunks.append(b"\x00" * pad)
            self.bin_len += pad
        bv: dict = {"buffer": 0, "byteOffset": self.bin_len, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        self.bin_chunks.append(raw)
        self.bin_len += len(raw)
        return bv_idx

    def add_accessor(
        self,
        arr: np.ndarray,
        acc_type: str,
        comp_type: int,
        target: Optional[int] = None,
        with_minmax: bool = False,
    ) -> int:
        arr = np.ascontiguousarray(arr)
        bv = self._append_bytes(arr.tobytes(), target=target)
        acc: dict = {"bufferView": bv, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type}
        if with_minmax and arr.size > 0:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(v) for v in arr.min(axis=0)]
                acc["max"] = [float(v) for v in arr.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_png_texture(self, png_bytes: bytes) -> int:
        bv = self._append_bytes(png_bytes)
        img_idx = len(self.images)
        self.images.append({"bufferView": bv, "mimeType": "image/png"})
        if not self.samplers:
            self.samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 33071})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    def add_material(
        self,
        name: str,
        roughness: float = 0.55,
        metallic: float = 0.0,
        base_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        tex_idx: Optional[int] = None,
        emissive: Optional[Tuple[float, float, float]] = None,
        double_sided: bool = False,
    ) -> int:
        pbr: dict = {
            "baseColorFactor": list(base_color),
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        }
        if tex_idx is not None:
            pbr["baseColorTexture"] = {"index": tex_idx}
        mat: dict = {"name": name, "pbrMetallicRoughness": pbr}
        if emissive is not None:
            mat["emissiveFactor"] = list(emissive)
        if double_sided:
            mat["doubleSided"] = True
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_static_mesh(
        self,
        name: str,
        pos: np.ndarray,
        idx: np.ndarray,
        mat_idx: int,
        col_lin: Optional[np.ndarray] = None,
        uv: Optional[np.ndarray] = None,
    ) -> int:
        normals = compute_smooth_normals(pos, idx)
        if name == "eyeball_mesh":
            # The UV split and polar vertices share an analytic sphere normal.
            normals = pos / np.linalg.norm(pos, axis=1, keepdims=True)
        attrs: dict = {
            "POSITION": self.add_accessor(pos.astype(np.float32), "VEC3", 5126, 34962, with_minmax=True),
            "NORMAL": self.add_accessor(normals.astype(np.float32), "VEC3", 5126, 34962),
        }
        if col_lin is not None:
            attrs["COLOR_0"] = self.add_accessor(col_lin.astype(np.float32), "VEC3", 5126, 34962)
        if uv is not None:
            attrs["TEXCOORD_0"] = self.add_accessor(uv.astype(np.float32), "VEC2", 5126, 34962)

        idx_arr = idx.astype(np.uint16) if len(pos) < 65535 else idx.astype(np.uint32)
        idx_comp = 5123 if len(pos) < 65535 else 5125
        idx_acc = self.add_accessor(idx_arr, "SCALAR", idx_comp, 34963)

        m_idx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}]})
        return m_idx

    def add_morph_mesh(self, name: str, builders: List[PrimitiveBuilder]) -> int:
        primitives: List[dict] = []
        for b in builders:
            pos, normals, col, idx, morphs = b.finalize()
            attrs: dict = {
                "POSITION": self.add_accessor(pos, "VEC3", 5126, 34962, with_minmax=True),
                "NORMAL": self.add_accessor(normals, "VEC3", 5126, 34962),
                "COLOR_0": self.add_accessor(col, "VEC3", 5126, 34962),
            }
            idx_arr = idx.astype(np.uint16) if len(pos) < 65535 else idx.astype(np.uint32)
            idx_comp = 5123 if len(pos) < 65535 else 5125
            idx_acc = self.add_accessor(idx_arr, "SCALAR", idx_comp, 34963)

            targets: List[dict] = []
            for m_i in range(68):
                delta = morphs[:, m_i, :]
                nz = np.flatnonzero(np.max(np.abs(delta), axis=1) > 1e-5)
                if len(nz) == 0:
                    t_acc = len(self.accessors)
                    self.accessors.append(
                        {
                            "componentType": 5126,
                            "count": int(len(pos)),
                            "type": "VEC3",
                            "min": [0.0, 0.0, 0.0],
                            "max": [0.0, 0.0, 0.0],
                        }
                    )
                elif len(nz) < int(len(pos) * 0.80):
                    idx_type = 5123 if len(pos) < 65535 else 5125
                    idx_dtype = np.uint16 if len(pos) < 65535 else np.uint32
                    sp_idx_bv = self._append_bytes(np.ascontiguousarray(nz.astype(idx_dtype)).tobytes())
                    sp_vals = np.ascontiguousarray(delta[nz].astype(np.float32))
                    sp_val_bv = self._append_bytes(sp_vals.tobytes())
                    mn = np.minimum(0.0, sp_vals.min(axis=0))
                    mx = np.maximum(0.0, sp_vals.max(axis=0))
                    t_acc = len(self.accessors)
                    self.accessors.append(
                        {
                            "componentType": 5126,
                            "count": int(len(pos)),
                            "type": "VEC3",
                            "min": [float(v) for v in mn],
                            "max": [float(v) for v in mx],
                            "sparse": {
                                "count": int(len(nz)),
                                "indices": {"bufferView": sp_idx_bv, "componentType": idx_type},
                                "values": {"bufferView": sp_val_bv},
                            },
                        }
                    )
                else:
                    t_acc = self.add_accessor(delta, "VEC3", 5126, 34962, with_minmax=True)
                target = {"POSITION": t_acc}
                # A closed lid faces forward even though the resting lid
                # faces up/down. Rotate its shading along with its surface.
                if b.morph_normals:
                    if len(nz):
                        normal_delta = compute_smooth_normals(pos + delta, idx) - normals
                        target["NORMAL"] = self.add_accessor(normal_delta, "VEC3", 5126, 34962)
                    else:
                        target["NORMAL"] = t_acc  # same all-zero accessor
                targets.append(target)

            primitives.append({"attributes": attrs, "indices": idx_acc, "material": b.material_idx, "targets": targets})

        m_idx = len(self.meshes)
        self.meshes.append(
            {"name": name, "primitives": primitives, "weights": [0.0] * 68, "extras": {"targetNames": OPENXR_NAMES}}
        )
        return m_idx

    def export_glb(self, out_path: str, root_nodes: List[int], scene_extras: dict) -> None:
        pad = (4 - (self.bin_len % 4)) % 4
        if pad:
            self.bin_chunks.append(b"\x00" * pad)
            self.bin_len += pad
        bin_data = b"".join(self.bin_chunks)

        gltf = {
            "asset": {"version": "2.0", "generator": "GNM-JS Stylized OpenXR Generator v3"},
            "scene": 0,
            "scenes": [{"name": "StylizedOpenXRScene", "nodes": root_nodes, "extras": scene_extras}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "textures": self.textures,
            "images": self.images,
            "samplers": self.samplers,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(bin_data)}],
        }
        if self.extensions:
            gltf["extensionsUsed"] = gltf["extensionsRequired"] = self.extensions
        for k in ("textures", "images", "samplers"):
            if not gltf[k]:
                del gltf[k]

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        jpad = (4 - (len(json_bytes) % 4)) % 4
        if jpad:
            json_bytes += b" " * jpad

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
        with open(out_path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total_len))
            f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(bin_data), 0x004E4942))
            f.write(bin_data)


def generate_character_glb(spec: CharacterSpec, out_dir: str) -> str:
    w = GlbWriter()

    eye_png = make_eyeball_texture(spec.iris_rgb, spec.iris_ring_rgb, cat_slit=spec.cat_slit)
    eye_tex = w.add_png_texture(eye_png)

    mat_skin = w.add_material("stylized_skin", roughness=0.66, metallic=0.0)
    mat_lids = w.add_material("stylized_lids", roughness=0.52, metallic=0.0, double_sided=True)
    mat_mouth_in = w.add_material("stylized_mouth_cavity", roughness=0.88, metallic=0.0, double_sided=True)
    mat_brow = w.add_material("stylized_brow", roughness=0.74, metallic=0.0)
    mat_teeth = w.add_material("stylized_teeth", roughness=0.16, metallic=0.0)
    mat_tongue = w.add_material("stylized_tongue", roughness=0.20, metallic=0.0)
    mat_eye = w.add_material("stylized_eye", roughness=0.21, metallic=0.0, tex_idx=eye_tex)
    mat_torso = w.add_material("stylized_outfit", roughness=0.68, metallic=0.0)
    mat_prop = w.add_material(
        "stylized_prop",
        roughness=0.22 if spec.kind == "frog" else 0.16,
        metallic=0.38 if spec.kind == "frog" else 0.05,
        emissive=(0.03, 0.35, 0.48) if spec.kind == "alien" else None,
    )

    # 1. Head skin + accents
    pb_skin = PrimitiveBuilder(mat_skin)
    h_pos, h_idx, h_col, h_morph, weld_pairs, (cav_pos, cav_idx, cav_col, cav_morph) = build_sculpted_head_with_mouth(spec)
    pb_skin.add(h_pos, h_idx, h_col, h_morph, weld_pairs=weld_pairs)
    acc_pos, acc_idx, acc_col, acc_morph, metal_prop = build_accents(spec)
    pb_skin.add(acc_pos, acc_idx, acc_col, acc_morph)

    # 2. Dedicated double-sided eyelids (full Wink & Blink coverage!)
    pb_lids = PrimitiveBuilder(mat_lids, morph_normals=True)
    lid_pos, lid_idx, lid_col, lid_morph = build_eyelids(spec)
    pb_lids.add(lid_pos, lid_idx, lid_col, lid_morph)

    # 3. Dedicated double-sided dark inner oral cavity (zero neck/background peeking!)
    pb_cav = PrimitiveBuilder(mat_mouth_in)
    pb_cav.add(cav_pos, cav_idx, cav_col, cav_morph)

    pb_brows = PrimitiveBuilder(mat_brow)
    b_pos, b_idx, b_col, b_morph = build_eyebrows(spec)
    pb_brows.add(b_pos, b_idx, b_col, b_morph)

    pb_teeth = PrimitiveBuilder(mat_teeth)
    te_pos, te_idx, te_col, te_morph = build_teeth(spec)
    pb_teeth.add(te_pos, te_idx, te_col, te_morph)

    pb_tongue = PrimitiveBuilder(mat_tongue)
    to_pos, to_idx, to_col, to_morph = build_tongue(spec)
    pb_tongue.add(to_pos, to_idx, to_col, to_morph)

    head_mesh_idx = w.add_morph_mesh("OpenXRAvatarMesh", [pb_skin, pb_lids, pb_cav, pb_brows, pb_teeth, pb_tongue])

    prop_mesh_idx: Optional[int] = None
    if metal_prop is not None:
        mp_pos, mp_idx, mp_col = metal_prop
        prop_mesh_idx = w.add_static_mesh("head_prop_mesh", mp_pos, mp_idx, mat_prop, col_lin=srgb_to_linear(mp_col))

    eb_pos, eb_uv, eb_idx = make_sphere(34, 48, radius=(spec.eye_r, spec.eye_r, spec.eye_r), z_pole=True)
    eye_mesh_idx = w.add_static_mesh("eyeball_mesh", eb_pos, eb_idx, mat_eye, uv=eb_uv)

    (to_p, to_i, to_c), (nk_p, nk_i, nk_c) = build_torso_and_neck(spec)
    torso_mesh_idx = w.add_static_mesh("torso_mesh", to_p, to_i, mat_torso, col_lin=to_c)
    neck_mesh_idx = w.add_static_mesh("neck_mesh", nk_p, nk_i, mat_skin, col_lin=nk_c)

    head_children = [6, 7, 8]
    if prop_mesh_idx is not None:
        head_children.append(9)

    w.nodes = [
        {"name": "avatar_root", "children": [1, 2]},
        {"name": "torso_node", "mesh": torso_mesh_idx},
        {"name": "cn_neckBase_jnt", "translation": [0.0, 1.33, 0.0], "children": [3]},
        {"name": "cn_neckMid_jnt", "translation": [0.0, 0.05, 0.0], "children": [4, 5]},
        {"name": "neck_node", "mesh": neck_mesh_idx},
        {"name": "cn_head_jnt", "translation": [0.0, 0.09, 0.0], "children": head_children},
        {"name": "avatar_mesh", "mesh": head_mesh_idx},
        {"name": "lf_eye_jnt", "translation": [spec.eye_x, spec.eye_y, spec.eye_z], "mesh": eye_mesh_idx},
        {"name": "rt_eye_jnt", "translation": [-spec.eye_x, spec.eye_y, spec.eye_z], "mesh": eye_mesh_idx},
    ]
    if prop_mesh_idx is not None:
        w.nodes.append({"name": "head_prop_node", "mesh": prop_mesh_idx})

    out_path = os.path.join(out_dir, spec.filename)
    # Tell the driver the eye targets deform lids only, alongside eyeball joints.
    w.export_glb(out_path, [0], {
        "gnm_lid_follow": True,
        "gnm_lip_seal": True,
        "gnm_target_z": 1.47,
        "character": spec.display_name,
    })
    return out_path


def main() -> None:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "public", "avatars")
    os.makedirs(out_dir, exist_ok=True)
    for spec in CHARACTERS:
        path = generate_character_glb(spec, out_dir)
        size_kb = os.path.getsize(path) / 1024.0
        print(f"Generated {spec.display_name:7s} -> {path} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
