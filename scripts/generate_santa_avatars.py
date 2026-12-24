#!/usr/bin/env python3
"""
Writes the two Santas of the desktop app as avatar files for the web app
(`public/avatars/santa-cartoon.glb` and `santa.glb`).

    uv run --project native --all-extras scripts/generate_santa_avatars.py

Needs Google's GNM head (`gnm-tracker setup --gnm-head`). The desktop app bends that head with 383 expression
values. An avatar file has the 68 OpenXR shapes instead, so this script looks for the 383 values that make
Google's expression mapper answer with one OpenXR shape at a time, and stores the head bent by each of them.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "native")]

from generate_stylized_avatars import IDX, OPENXR_NAMES, GlbWriter, build_eyelids, compute_smooth_normals, srgb_to_linear  # noqa: E402

from gnm_tracker.app import gnm_head_santa as santa  # noqa: E402
from gnm_tracker.app.openxr_mapper import OpenXRExpressionMapper  # noqa: E402
from gnm_tracker.app.paths import default_mapper_path  # noqa: E402

FACE = np.r_[0:50, 100:150, 200:350]  # the GNM values that the mapper reads for the face, and for the tongue
TONGUE = np.r_[350:362]
SCALE = 0.90  # GNM is life-size; this fits Santa and his hat into the view of the other avatars
EYE_LEVEL = 1.505
UNIT = 0.05  # metres in one unit of the face mesh: movements are stored as fractions of it


# -- 68 OpenXR shapes from 383 GNM values --------------------------------------------------------


class ShapeFinder:
    def __init__(self) -> None:
        self.w = OpenXRExpressionMapper(default_mapper_path()).w

    def _layer(self, x, g, b):
        d = x - x.mean(1, keepdims=True)
        v = d / np.sqrt((d * d).mean(1, keepdims=True) + self.w.eps) * g + b
        return 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v**3)))

    def face(self, x: np.ndarray) -> np.ndarray:
        """The mapper for many inputs at once, without its final clipping to 0..1."""
        w = self.w
        h = self._layer(x @ w.w_in.T + w.b_in, w.ln0_g, w.ln0_b)
        a = self._layer(h @ w.w_b1_1.T + w.b_b1_1, w.ln1_g, w.ln1_b) @ w.w_b1_2.T + w.b_b1_2
        b = self._layer(h @ w.w_b2_1.T + w.b_b2_1, w.ln2_g, w.ln2_b)
        b = self._layer(b @ w.w_b2_2.T + w.b_b2_2, w.ln3_g, w.ln3_b) @ w.w_b2_3.T + w.b_b2_3
        return 1.5 * w.scale63 / (1 + np.exp(-np.clip(np.concatenate([a, b], 1)[:, w.perm63], -40, 40)))

    def tongue(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        for m, b in ((w.w_t1, w.b_t1), (w.w_t2, w.b_t2), (w.w_t3, w.b_t3)):
            x = np.maximum(0, x @ m.T + b)
        return 1 / (1 + np.exp(-np.clip(x @ w.w_t4.T + w.b_t4, -40, 40)))

    def solve(self, f, n: int, k: int) -> np.ndarray:
        """Small input for which output `k` of `f` is near 1 and the others stay as they are at rest."""
        step, eye = 1e-3, np.eye(n)
        rest = np.minimum(f(np.zeros((1, n)))[0], 0.1)
        weight = np.where(np.arange(len(rest)) == k, 1.5, 0.6)
        rng = np.random.default_rng(0)
        starts = [np.zeros(n)] + [rng.normal(size=n) * s for s in (0.5, 1.0, 1.5)]
        if n == len(TONGUE):
            starts = sorted(starts + list(rng.normal(size=(60, n)) * 2), key=lambda s: -f(s[None])[0][k])[:4]
        best = (np.inf, starts[0])
        for x in starts:
            for _ in range(30):  # the logarithm has a slope even where the output is flat at zero
                y = np.log(np.maximum(f(np.vstack([x, x + step * eye]))[:, k], 1e-12))
                if y[0] > np.log(0.25):
                    break
                g = (y[1:] - y[0]) / step
                x = 0.99 * x + 0.35 * g / (np.linalg.norm(g) + 1e-12)
            for s in range(18):
                want = rest.copy()
                want[k] = min(1.0, 0.3 + 0.06 * s)
                y = f(np.vstack([x, x + step * eye]))
                a, r = ((y[1:] - y[0]).T / step) * weight[:, None], (y[0] - want) * weight
                x = x - np.linalg.solve(a.T @ a + 0.012 * eye, a.T @ r + 0.002 * x)
            y = f(x[None])[0]
            miss = np.delete(y - rest, k)
            best = min(best, (2 * (1 - y[k]) ** 2 + float(miss @ miss) + 0.001 * float(x @ x), x), key=lambda b: b[0])
            if y[k] > 0.5:
                break
        return best[1]

    def refine(self, values: np.ndarray) -> np.ndarray:
        """Adjusts the shapes so that together they rebuild random expressions as well as they can."""
        x = np.zeros((12000, 383))
        used = np.r_[FACE, TONGUE]
        x[:, used] = np.random.default_rng(0).normal(size=(len(x), len(used)))
        y = np.concatenate([self.face(x[:, FACE]), self.tongue(x[:, TONGUE])], axis=1).clip(0, 1)
        y[:, [k for k, name in enumerate(OPENXR_NAMES) if name.startswith("EyesLook")]] = 0
        return values + np.linalg.solve(y.T @ y + 30 * np.eye(68), y.T @ (x - y @ values))

    def run(self) -> np.ndarray:
        """(68, 383) GNM values, one row for each OpenXR shape."""
        values = np.zeros((68, 383))
        for k in range(68):
            if OPENXR_NAMES[k].startswith("EyesLook"):
                continue  # the gaze turns the eyes; `shape_offsets` lets the lids follow
            f, use, out = (self.face, FACE, k) if k < 63 else (self.tongue, TONGUE, k - 63)
            values[k, use] = self.solve(f, len(use), out)
        return self.refine(values).astype(np.float32)


def mirrored_name(name: str) -> str:
    for a, b in (("Left", "Right"), ("LB", "RB"), ("LT", "RT")):
        if a in name[1:] or b in name[1:]:
            return name.replace(a, "#").replace(b, a).replace("#", b)
    return name[:-1] + {"L": "R", "R": "L"}.get(name[-1], name[-1])


def shape_offsets(model: santa.SantaHeadModel, values: np.ndarray) -> np.ndarray:
    """(68, V, 3) movement of the GNM vertices, the same on both sides of the face."""
    v = model.template_verts
    offsets = (values @ model.expr_basis_t.T).reshape(68, len(v), 3)
    flip = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    twin = np.empty(len(v), dtype=int)
    for i in range(0, len(v), 1000):
        twin[i : i + 1000] = np.argmin(((v[i : i + 1000, None] * flip - v[None]) ** 2).sum(2), axis=1)
    out = np.zeros_like(offsets)
    for k, name in enumerate(OPENXR_NAMES):
        out[k] = 0.5 * (offsets[k] + offsets[IDX.get(mirrored_name(name), k)][twin] * flip)
    for name in ("TongueUp", "TongueDown"):  # these only register for very large values
        out[IDX[name]] *= 0.45
    for side in "LR":
        closed, raised, tight = (out[IDX[n + side]] for n in ("EyesClosed", "UpperLidRaiser", "LidTightener"))
        out[IDX["EyesLookDown" + side]] = 0.38 * closed
        out[IDX["EyesLookUp" + side]] = 0.45 * raised
        out[IDX["EyesLookLeft" + side]] = out[IDX["EyesLookRight" + side]] = 0.15 * tight
    return out


# -- textures ------------------------------------------------------------------------------------


def _smooth_noise(shape: tuple[int, int], sigma: tuple[float, float], seed: int) -> np.ndarray:
    """Noise in 0..1 that repeats at the edges, blurred by `sigma` pixels."""
    spectrum = np.fft.rfft2(np.random.default_rng(seed).normal(size=shape))
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    out = np.fft.irfft2(spectrum * np.exp(-2 * np.pi**2 * ((fy * sigma[0]) ** 2 + (fx * sigma[1]) ** 2)), shape)
    return np.clip(0.5 + out / (4.0 * out.std()), 0, 1)


def _normal_map(height: np.ndarray, per_pixel: tuple[float, float]) -> np.ndarray:
    """RGB normals of a height field whose rows run downwards."""
    dy, dx = np.gradient(height)
    n = np.stack([-dx / per_pixel[0], dy / per_pixel[1], np.ones_like(height)], axis=2)
    return 127.5 * (n / np.linalg.norm(n, axis=2, keepdims=True) + 1)


def fur_textures(size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    h = 0.6 * _smooth_noise((size, size), (30, 1.2), 1) + 0.4 * _smooth_noise((size, size), (45, 4.0), 2)
    y = np.arange(size) / size * 2 * np.pi
    sway = np.round(5 * np.sin(y) + 3 * np.sin(2 * y + 1)).astype(int)
    h = np.stack([np.roll(row, s) for row, s in zip(h, sway)])
    return np.repeat((255 * (0.70 + 0.30 * h))[..., None], 3, 2), _normal_map(h, (0.22, 0.22))


SKIN_BOX = (-0.10, 0.18, 0.20, 0.20)  # left, bottom, width and height of the face covered by the skin textures


def skin_textures(size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """The wrinkles that the desktop app draws in its shader (`skinHeight`), as colour and normals."""
    x0, y0, w, _ = SKIN_BOX
    x, y = np.meshgrid(x0 + (np.arange(size) + 0.5) / size * w, y0 + w - (np.arange(size) + 0.5) / size * w)
    px = size / w  # pixels per metre
    step = santa._smooth

    def noise(per_metre: float, seed: int) -> np.ndarray:
        return _smooth_noise((size, size), (0.4 * px / per_metre,) * 2, seed)

    def crease(d, width):
        return np.exp(-((d / width) ** 2))

    qx, qy = x + 0.0022 * (noise(85, 1) - 0.5), y + 0.0022 * (noise(85, 2) - 0.5)
    ax, h = np.abs(qx), np.zeros_like(x)
    for i in range(4):
        line = 0.3365 + 0.0068 * i + 0.0025 * np.cos(qx * 62) - 6 * qx * qx
        h -= 0.00050 * (1 - step(0.030, 0.056, ax)) * (0.35 + 0.9 * noise(70, 10 + i)) * crease(qy - line, 0.0011)
    h -= 0.00016 * crease(ax - 0.0058, 0.0012) * step(0.309, 0.315, qy) * (1 - step(0.325, 0.333, qy))
    cx, cy = ax - 0.0465, qy - 0.3005
    r, a = np.hypot(cx, cy), np.arctan2(cy, np.maximum(cx, 1e-5))
    rays = (0.5 + 0.5 * np.cos(a * 11 + 0.6)) ** 5 * step(-0.95, -0.6, a) * (1 - step(0.55, 0.9, a))
    h -= 0.00042 * rays * (cx > 0) * step(0.004, 0.008, r) * (1 - step(0.013, 0.024, r))
    ex, ey = (ax - 0.0315) / 1.45, qy - 0.3035
    d = np.hypot(ex, ey)
    under = step(0.35, 0.85, -ey / np.maximum(d, 1e-5))
    h -= under * (0.00034 * crease(d - 0.0118, 0.0009) + 0.00055 * crease(d - 0.0172, 0.0016) + 0.00020 * crease(d - 0.0215, 0.0010))
    t = np.clip((0.264 - qy) / 0.030, 0, 1)
    h -= 0.00090 * crease(ax - 0.0200 - 0.0175 * t**0.8, 0.0023) * step(0, 0.15, t) * (1 - step(0.85, 1.0, t))
    color = np.ones((size, size, 3))
    patches = step(0.35, 0.85, 0.6 * noise(130, 20) + 0.4 * noise(420, 21))[..., None]
    color *= (1 - patches) * np.array([1.0, 0.99, 0.98]) + patches * np.array([0.97, 0.86, 0.83])
    deep = 0.6 * np.clip(-h / 0.0007, 0, 1)[..., None]
    color *= (1 - deep) + deep * np.array([0.82, 0.68, 0.64])
    h += 0.00005 * noise(700, 30) + 0.00009 * noise(230, 31)
    edge = np.minimum.reduce([x - x0, x0 + w - x, y - y0, y0 + w - y])  # the texture ends flat and white
    fade = step(0.0, 0.010, edge)
    return 255 * (1 - fade[..., None] * (1 - color)), _normal_map(h * fade, (1 / px, 1 / px))


# -- avatar file ---------------------------------------------------------------------------------


class WebSanta(santa.SantaHeadModel):
    """The desktop Santa with fewer, thicker hairs."""

    def _add_hairs(self, parent, count, length, flow, width=0.0008, wave=0.0, **options):
        share, wider = (0.20, 2.3) if self.cartoon else (0.15, 2.7)
        super()._add_hairs(parent, int(count * share), length, flow, width=width * wider, wave=wave, **options)


class SantaWriter(GlbWriter):
    def texture(self, rgb: np.ndarray, repeat: bool) -> int:
        data = io.BytesIO()
        Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)).save(data, "JPEG", quality=88, subsampling=0)
        self.images.append({"bufferView": self._append_bytes(data.getvalue()), "mimeType": "image/jpeg"})
        wrap = 10497 if repeat else 33071
        self.samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": wrap, "wrapT": wrap})
        self.textures.append({"sampler": len(self.samplers) - 1, "source": len(self.images) - 1})
        return len(self.textures) - 1

    def _offsets(self, delta: np.ndarray, short: bool, smallest: float) -> int:
        """Movement of the vertices that move by more than `smallest`, in 16 or 8 bits."""
        kind, most, code = (np.int16, 32767, 5122) if short else (np.int8, 127, 5120)
        rows = np.flatnonzero(np.abs(delta).max(axis=1) > smallest)
        values = np.round(np.clip(delta[rows], -1, 1) * most).astype(kind)
        accessor = {"componentType": code, "normalized": True, "count": len(delta), "type": "VEC3", "min": [0] * 3, "max": [0] * 3}
        if len(rows):
            accessor["min"] = [int(v) for v in np.minimum(values.min(axis=0), 0)]
            accessor["max"] = [int(v) for v in np.maximum(values.max(axis=0), 0)]
            accessor["sparse"] = {
                "count": len(rows),
                "indices": {"bufferView": self._append_bytes(rows.astype(np.uint16).tobytes()), "componentType": 5123},
                "values": {"bufferView": self._append_bytes(values.tobytes())},
            }
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def _packed(self, values: np.ndarray, kind: type, code: int) -> int:
        """Three values per vertex as fractions of the largest `kind`, padded to four."""
        rows = np.zeros((len(values), 4), dtype=kind)
        rows[:, :3] = np.round(values * np.iinfo(kind).max)
        view = self._append_bytes(rows.tobytes(), target=34962)
        self.buffer_views[view]["byteStride"] = rows.itemsize * 4
        self.accessors.append({"bufferView": view, "componentType": code, "normalized": True, "count": len(rows), "type": "VEC3"})
        return len(self.accessors) - 1

    def primitive(self, mesh: SimpleNamespace, tris: np.ndarray, material: int, moving: bool, skin: bool, center=0.0, uv=None) -> dict:
        """`skin` keeps small movements and turns the shading along; hair does neither, to save space."""
        used, idx = np.unique(tris, return_inverse=True)
        assert not moving or np.abs(mesh.move[:, used]).max() < UNIT
        assert len(used) < 65535
        attributes = {
            "POSITION": self.add_accessor(((mesh.pos[used] - center) / (UNIT if moving else 1.0)).astype(np.float32), "VEC3", 5126, 34962, with_minmax=True),
            "NORMAL": self._packed(mesh.nrm[used], np.int8, 5120),
            "COLOR_0": self._packed(np.clip(mesh.col[used], 0, 1), np.uint16, 5123),
        }
        if uv is not None:
            attributes["TEXCOORD_0"] = self.add_accessor(uv[used].astype(np.float32), "VEC2", 5126, 34962)
        out = {
            "attributes": attributes,
            "indices": self.add_accessor(idx.reshape(-1).astype(np.uint16), "SCALAR", 5123, 34963),
            "material": material,
        }
        if moving:
            out["targets"] = []
            for k in range(68):
                move = mesh.move[k, used]
                if not skin and np.abs(move).max() < 0.0020:
                    move = np.zeros_like(move)
                target = {"POSITION": self._offsets(move / UNIT, skin, (0.0003 if skin else 0.0010) / UNIT)}
                if skin:
                    target["NORMAL"] = self._offsets(mesh.turn[k, used], False, 0.05)
                out["targets"].append(target)
        return out

    def mesh(self, name: str, primitives: list[dict]) -> int:
        out = {"name": name, "primitives": primitives}
        if "targets" in primitives[0]:
            out |= {"weights": [0.0] * 68, "extras": {"targetNames": OPENXR_NAMES}}
        self.meshes.append(out)
        return len(self.meshes) - 1


def write_avatar(path: Path, cartoon: bool, values: np.ndarray) -> None:
    model = WebSanta(cartoon=cartoon)
    n, tris, uv = model.num_source_verts, model.triangles.astype(np.int64), model.uvs
    offsets = shape_offsets(model, values)

    def bend(offset) -> tuple[np.ndarray, np.ndarray]:
        pos = model.reshape(model.template_verts + offset, model.template_joints)[0].copy()
        return pos, santa._normals(pos[:n], tris[model.triangles.max(axis=1) < n])

    pos, soft = bend(0.0)
    mesh = SimpleNamespace(pos=pos, col=model.colors, nrm=np.concatenate([soft, model.part_normals[n:]]))
    mesh.move, mesh.turn = np.zeros((68, *pos.shape), np.float32), np.zeros((68, *pos.shape), np.float32)
    for k in range(68):
        bent, normals = bend(offsets[k])
        mesh.move[k] = bent - pos
        mesh.turn[k, :n] = normals - soft

    # What each vertex belongs to: 0 moves with the face, 1 only with the head, 2 stays with the body, 3 and 4 are the eyes
    owner = np.zeros(len(pos), dtype=int)
    for joint, part in model.parts:
        if joint in (2, 3):
            owner[part] = joint + 1
        elif joint is None:
            owner[part] = 2
        elif np.abs(mesh.move[:, part]).max() < 0.0012:
            owner[part] = 1
    owner[model.hat_part :][owner[model.hat_part :] == 0] = 1
    if cartoon:
        eye_centers = [model._eye_center * (s, 1, 1) for s in (1, -1)]
        skip = np.zeros(len(pos), dtype=bool)
        for _, lids in model._eye_parts:
            for part, *_ in lids:
                skip[part] = True
        tris = tris[~skip[tris[:, 0]]]
    else:
        eye_centers = [model.template_joints[k] for k in (2, 3)]
        white = np.zeros(len(pos), dtype=bool)
        white[:n] = np.isclose(uv[:n, 0], 0.12)
        owner[white] = np.where(pos[white, 0] > 0, 3, 4)

    w = SantaWriter()
    w.extensions = ["KHR_mesh_quantization"]
    fur_color, fur_normal = (w.texture(t, repeat=True) for t in fur_textures())
    skin_maps = [w.texture(t, repeat=False) for t in skin_textures()] if not cartoon else None
    # Materials by the desktop app's (roughness, 0), or fur and old skin; see `u_uv_is_material` in gl_renderer.py
    look = np.where(uv[:, 0] >= 0.999, 9.0, np.where(uv[:, 0] < -0.5, -1.0, np.round(uv[:, 0], 2)))
    look[look == 0] = 0.52
    for part, *_ in model._hairs:
        look[part] = 8.0
    materials: dict[float, int] = {}

    def material(kind: float) -> int:
        if kind not in materials:
            rough = {9.0: 0.92, 8.0: 0.90, -1.0: 0.56}.get(kind, kind)
            i = materials[kind] = w.add_material(f"santa_{'skin' if kind < 0 else 'fur' if kind > 1 else 'part'}_{len(materials)}", roughness=float(rough))
            if kind == 9.0 or (kind < 0 and skin_maps):
                color, normal = (fur_color, fur_normal) if kind == 9.0 else skin_maps
                w.materials[i]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": color}
                w.materials[i]["normalTexture"] = {"index": normal, "scale": 0.8 if kind == 9.0 else 1.0}
        return materials[kind]

    x0, y0, width, height = SKIN_BOX
    fur_uv = np.stack([(uv[:, 0] - 1.0) / 0.045, uv[:, 1] / 0.085], axis=1)
    skin_uv = np.stack([(-1.2 - uv[:, 0] - x0) / width, 1.0 - (uv[:, 1] - y0) / height], axis=1)

    def build(name: str, who: int, center=0.0) -> int:
        mine, primitives = tris[owner[tris[:, 0]] == who], []
        for kind in np.unique(look[mine[:, 0]]):
            part = mine[look[mine[:, 0]] == kind]
            coords = fur_uv if kind == 9.0 else skin_uv if kind < 0 and skin_maps else None
            primitives.append(w.primitive(mesh, part, material(kind), who == 0, bool(part.min() < n), center, coords))
        if who == 0 and cartoon:
            primitives.append(lids())
        return w.mesh(name, primitives)

    def lids() -> dict:
        x, y, z = model._eye_center
        spec = SimpleNamespace(eye_x=x, eye_y=y, eye_z=z, eye_r=santa.EYE_RADIUS, skin_rgb=santa.LID, brow_rgb=santa.LASH)
        p, i, c, m = build_eyelids(spec)
        rest = compute_smooth_normals(p, i)
        m = m.transpose(1, 0, 2)
        turn = np.stack([compute_smooth_normals(p + d, i) - rest for d in m])
        lid = SimpleNamespace(pos=p, nrm=rest, col=srgb_to_linear(c), move=m, turn=turn)
        kind = w.add_material("santa_lids", roughness=0.55, double_sided=True)
        return w.primitive(lid, i.reshape(-1, 3).astype(np.int64), kind, True, True)

    head = model.template_joints[1]
    base, mid = head - [0, 0.105, 0.010], head - [0, 0.050, 0.004]
    meshes = [build("santa_face", 0), build("santa_hat", 1), build("santa_coat", 2)]
    eyes = [build(f"santa_eye_{'lr'[e]}", 3 + e, eye_centers[e]) for e in range(2)]

    def place(offset) -> list[float]:
        return [float(v) for v in offset]

    w.nodes = [
        {"name": "avatar_root", "scale": [SCALE] * 3, "translation": [0.0, EYE_LEVEL - SCALE * float(eye_centers[0][1]), 0.0], "children": [1, 2]},
        {"name": "torso_node", "mesh": meshes[2]},
        {"name": "cn_neckBase_jnt", "translation": place(base), "children": [3]},
        {"name": "cn_neckMid_jnt", "translation": place(mid - base), "children": [4]},
        {"name": "cn_head_jnt", "translation": place(head - mid), "children": [5, 6, 7, 8]},
        {"name": "avatar_mesh", "mesh": meshes[0], "translation": place(-head), "scale": [UNIT] * 3},
        {"name": "head_prop_node", "mesh": meshes[1], "translation": place(-head)},
        {"name": "lf_eye_jnt", "mesh": eyes[0], "translation": place(eye_centers[0] - head)},
        {"name": "rt_eye_jnt", "mesh": eyes[1], "translation": place(eye_centers[1] - head)},
    ]
    name = "Santa (Cartoon)" if cartoon else "Santa"
    w.export_glb(str(path), [0], {"gnm_lid_follow": True, "gnm_lip_seal": True, "gnm_target_z": 1.47, "character": name})
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, {len(pos)} vertices, {int((owner == 0).sum())} with shapes")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print("Looking for the 68 shapes, which takes a minute or two ...", flush=True)
    values = ShapeFinder().run()
    for cartoon in (True, False):
        write_avatar(ROOT / "public" / "avatars" / ("santa-cartoon.glb" if cartoon else "santa.glb"), cartoon, values)


if __name__ == "__main__":
    main()
