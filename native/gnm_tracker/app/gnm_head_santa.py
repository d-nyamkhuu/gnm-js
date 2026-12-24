"""
Santa, driven by Google's GNM head, in two versions.

Both add brows, a beard, a moustache, a hat and clothes as extra vertices; those on the face follow the skin
next to them. "santa" keeps GNM's own face, slightly aged, with wrinkles drawn by the shader, and wears wire
glasses. "santa-cartoon" also smooths GNM's
shapes once at load so that realistic folds disappear, adds apple cheeks and a round nose, and swaps the eyes
for large balls with round lids that open and close by as much as the GNM lids do.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .gnm_head_mesh import GnmHeadMeshModel

# These stand for the two versions wherever the app expects an avatar file
SANTA, SANTA_CARTOON = Path("santa"), Path("santa-cartoon")
SANTAS = {SANTA: "Santa (GNM Head)", SANTA_CARTOON: "Santa (Cartoon)"}

EYE_RADIUS = 0.0238
EYE_X, EYE_Y = 0.0264, 0.3065  # middle of the left eye; the right one is mirrored
IRIS, PUPIL = 0.46, 0.25  # radians from the front of the eyeball
# Angle of the lid edges above the middle of the eye, in degrees, for how far the tracked eye is open (1: neutral)
OPENNESS = (0.15, 0.40, 0.80, 1.25)
UPPER_LID, LOWER_LID = (-16.0, 16.0, 54.0, 68.0), (-16.0, -36.0, -56.0, -62.0)
IDENTITY = 0.5  # share of the tracked face shape that is kept

SKIN, SKIN_LIGHT, LID = (0.93, 0.62, 0.47), (0.96, 0.69, 0.55), (0.92, 0.60, 0.46)
BLUSH, LIPS, NOSE, NOSE_TIP = (0.94, 0.34, 0.30), (0.82, 0.38, 0.35), (0.94, 0.52, 0.43), (0.92, 0.33, 0.27)
LASH = (0.30, 0.15, 0.11)
FUR = (0.96, 0.95, 0.94)
RED = (0.62, 0.03, 0.05)
MATTE = 0.85  # roughness of cloth
GOLD, OLD_FUR = (0.78, 0.58, 0.30), (0.91, 0.88, 0.84)


def _smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _grid(rows: int, cols: int) -> np.ndarray:
    """Triangles of a `rows` x `cols` grid whose columns wrap around."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols), indexing="ij")
    a, b = r * cols + c, r * cols + (c + 1) % cols
    return np.stack([a, a + cols, b, b, a + cols, b + cols], axis=-1).reshape(-1, 3)


def _ellipsoid(center, radius, rows: int = 24, cols: int = 36) -> tuple[np.ndarray, np.ndarray]:
    v = np.linspace(1e-3, math.pi - 1e-3, rows)[:, None]
    u = np.linspace(0.0, 2.0 * math.pi, cols, endpoint=False)[None, :]
    p = np.stack([np.sin(v) * np.sin(u), np.cos(v) * np.ones_like(u), np.sin(v) * np.cos(u)], axis=-1)
    return p.reshape(-1, 3) * np.asarray(radius) + np.asarray(center), _grid(rows, cols)


def _tube(path: np.ndarray, radii: np.ndarray, closed: bool = False, cols: int = 12, flat: float = 1.0,
          up=(0.0, 1.0, 0.0)):
    """A tube along `path`; returns vertices, triangles and the path index of every vertex."""
    n = len(path)
    tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0) if closed else np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, np.asarray(up))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, tangent)
    a = np.linspace(0.0, 2.0 * math.pi, cols, endpoint=False)
    ring = side[:, None] * np.cos(a)[None, :, None] * flat + up[:, None] * np.sin(a)[None, :, None]
    verts = (path[:, None] + ring * radii[:, None, None]).reshape(-1, 3)
    tris = _grid(n, cols)
    if closed:
        c = np.arange(cols)
        a0, b0 = (n - 1) * cols + c, (n - 1) * cols + (c + 1) % cols
        tris = np.concatenate([tris, np.stack([a0, c, b0, b0, c, (c + 1) % cols], axis=-1).reshape(-1, 3)])
    return verts, tris, np.repeat(np.arange(n), cols)


def _outward(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Flips the triangles of a closed shape if they face inwards."""
    a, b, c = (verts[tris[:, k]] - verts.mean(0) for k in range(3))
    return tris if np.einsum("ij,ij->", a, np.cross(b, c)) > 0 else tris[:, [0, 2, 1]]


def _normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    face = np.cross(b - a, c - a)
    out = np.stack([sum(np.bincount(tris[:, k], face[:, i], len(verts)) for k in range(3)) for i in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _turn(degrees: float) -> np.ndarray:
    """Rotation around X that lifts the front by `degrees`, for row vectors."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _eyeball(iris_rgb=(0.05, 0.50, 0.60), glow_rgb=(0.25, 0.85, 0.85)):
    """Unit eyeball facing +Z with the avatars' iris and highlights as vertex colours."""
    v = np.concatenate([np.linspace(1e-3, 0.56, 34), np.linspace(0.62, 1.75, 10)])[:, None]
    u = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)[None, :]
    x, y = np.sin(v) * np.cos(u), np.sin(v) * np.sin(u)
    pos = np.stack([x, y, np.cos(v) * np.ones_like(u)], axis=-1).reshape(-1, 3)
    white = np.array([1.0, 0.99, 0.98]) * (1.0 - 0.12 * _smooth(0.8, 1.6, v))[..., None]
    k = IRIS / 0.84
    glow = _smooth(0.15 * k, -0.6 * k, y) * np.exp(-(((v - 0.66 * k) / (0.15 * k)) ** 2))
    iris = np.asarray(iris_rgb) * (0.75 - 0.30 * y / k)[..., None] + np.asarray(glow_rgb) * (0.45 * glow)[..., None]
    rim = _smooth(IRIS - 0.09, IRIS - 0.02, v)[..., None]
    iris = iris * (1 - rim) + np.array([0.03, 0.13, 0.17]) * rim
    core = (1.0 - _smooth(PUPIL - 0.02, PUPIL + 0.02, v))[..., None]
    iris = iris * (1 - core) + np.array([0.03, 0.03, 0.05]) * core
    for cx, cy, radius, strength in ((-0.24, 0.30, 0.170, 1.0), (0.24, -0.26, 0.075, 0.7)):
        d = np.hypot(x - cx * k, y - cy * k)
        dot = (strength * (1.0 - _smooth(radius * k - 0.012, radius * k + 0.012, d)))[..., None]
        iris = iris * (1 - dot) + dot
    mask = (1.0 - _smooth(IRIS - 0.012, IRIS + 0.012, v))[..., None]
    col = np.broadcast_to(white * (1 - mask) + iris * mask, (len(v), u.shape[1], 3)).reshape(-1, 3)
    return pos, _outward(pos, _grid(len(v), u.shape[1])), col


class SantaHeadModel(GnmHeadMeshModel):
    """`GnmHeadMeshModel` turned into Santa: a cartoon, or GNM's own face with Santa's hair, hat and coat."""

    def __init__(self, npz_path: Path | None = None, cartoon: bool = False) -> None:
        super().__init__(npz_path)
        self.cartoon = cartoon
        self.name = SANTAS[SANTA_CARTOON if cartoon else SANTA]
        self._rng = np.random.default_rng(24)
        self._brow_fit: np.ndarray | None = None
        self._out: np.ndarray | None = None
        with np.load(self.path, allow_pickle=False) as d:
            names = [str(x) for x in d["vertex_group_names"].tolist()]
            groups = {n: d["vertex_groups"][i] for i, n in enumerate(names)}
            tris = d["triangles"].astype(np.int64)

        # Leave out the eyeballs, gums, teeth, the skull under the hat and the bust under the coat
        v = self.template_verts
        elevation = np.degrees(np.arctan2(v[:, 1] - 0.325, np.hypot(v[:, 0], v[:, 2])))
        hidden = (elevation > 46.0) & (groups["skin_exterior"] > 0.5)
        for name in ("eyes", "gums", "teeth", "eye_sockets") if cartoon else ("eye_exteriors",):
            hidden |= groups[name] > 0.5
        bust = v[:, 1] < (0.135 if cartoon else 0.120)
        shown = tris[~(hidden | bust)[tris].any(axis=1)]
        kept = np.unique(shown)
        skull = self._skull_surface(groups)
        teeth = v[(groups["upper_teeth_and_gums"] > 0.5) & (groups["teeth"] > 0.5)]
        lid_edge = self._lid_edge(groups, tris)

        if cartoon:
            self._smooth_shapes(groups, kept)
        else:
            self.template_verts = self._aged(v, groups)[kept]
            self.expr_basis_t = np.ascontiguousarray(self.expr_basis_t.reshape(len(v), -1)[kept].reshape(-1, 383))
            self.id_basis_t = np.ascontiguousarray(self.id_basis_t.reshape(len(v), -1)[kept].reshape(-1, 253))
        index = np.full(len(v), -1)
        index[kept] = np.arange(len(kept))
        groups = {n: g[kept] for n, g in groups.items()}
        self.num_source_verts = len(kept)
        if cartoon:
            self._measure_lids(index[lid_edge])
            self._fit_brow(groups)
        head = self._reshape_skin(self.template_verts)
        self._rest = head

        self._parts_v, self._parts_t, self._parts_c = [], [index[shown]], [self._skin_colors(groups, head, self.colors[kept])]
        self._parts_n, self._parts_uv = [np.zeros_like(head)], [self._skin_material(groups, head)]
        self.parts = []
        self._binds: list[tuple] = []
        self._hairs: list[tuple[slice, slice, np.ndarray]] = []
        self._count = len(head)

        self._eye_parts: list[tuple] = []
        if cartoon:
            self._add_eyes()
            self._add_teeth(teeth)
            self._add_nose(groups)
        else:
            self._add_glasses(groups)
        self._add_brows(groups)
        self._add_beard(groups)
        self.hat_part = self._count  # the first vertex of the hat; the clothes follow
        self._add_hat(groups, skull)
        self._add_clothes()

        self._static = np.concatenate(self._parts_v).astype(np.float32)
        tri = np.concatenate(self._parts_t).astype(np.uint32)
        self.num_verts = self._count
        self.triangles = np.ascontiguousarray(tri)
        self.triangles_flat = np.ascontiguousarray(tri.reshape(-1))
        self.triangles_mirrored_flat = np.ascontiguousarray(tri[:, [0, 2, 1]].reshape(-1))
        self.num_faces = len(tri)
        self.colors = np.ascontiguousarray(np.power(np.clip(np.concatenate(self._parts_c), 0, 1), 2.2), dtype=np.float32)
        self.source_corners = tuple(self.triangles[: len(shown)].T.astype(np.intp))
        self.part_normals = np.ascontiguousarray(np.concatenate(self._parts_n), dtype=np.float32)
        self.skin_weights = np.ascontiguousarray(self.skin_weights[:, kept])
        self.skin_active = [np.flatnonzero(w > 1e-5) for w in self.skin_weights]
        self.uvs = np.ascontiguousarray(np.concatenate(self._parts_uv), dtype=np.float32)
        self.target_y = 0.262
        self.default_distance = 0.98

    # -- shape -----------------------------------------------------------------------------------

    def _smooth_shapes(self, groups: dict[str, np.ndarray], kept: np.ndarray) -> None:
        """Blurs the outer skin of the template and of every shape, except at the lips and lid edges."""
        v = self.template_verts
        skin = np.flatnonzero(groups["skin_exterior"] > 0.5)
        p = v[skin]
        eye_d = np.minimum(*(np.linalg.norm(p - self.template_joints[k], axis=1) for k in (2, 3)))
        mouth = p - np.array([0.0, 0.232, 0.124], dtype=np.float32)
        mouth_d = np.sqrt((mouth[:, 0] / 1.6) ** 2 + mouth[:, 1] ** 2 + mouth[:, 2] ** 2)
        socket_d = np.full(len(p), 1.0, dtype=np.float32)
        socket = v[groups["eye_sockets"] > 0.5]
        near_eye = np.flatnonzero(eye_d < 0.05)
        socket_d[near_eye] = np.sqrt(((p[near_eye, None] - socket[None]) ** 2).sum(2).min(1))
        nose = np.exp(-((p[:, 0] / 0.022) ** 2 + ((p[:, 1] - 0.272) / 0.024) ** 2)) * _smooth(0.09, 0.11, p[:, 2])
        sigma = 0.0090 + 0.0060 * np.maximum(nose, _smooth(0.300, 0.325, p[:, 1]))
        sigma *= _smooth(0.0, 0.012, socket_d) * (0.12 + 0.88 * _smooth(0.006, 0.026, mouth_d))
        sigma *= 1.0 - 0.8 * np.clip(groups["ears"][skin], 0, 1)
        sigma = np.maximum(sigma, 1e-4)

        # Upper and lower lips or lids must not pull on each other
        side = np.zeros(len(p), dtype=np.int8)
        side[(groups["upper_lip"][skin] > 0.3)] = 1
        side[(groups["lower_lip"][skin] > 0.3)] = -1
        lids = eye_d < 0.021
        side[lids] = np.where(p[lids, 1] > 0.3015, 1, -1)

        basis = np.concatenate([v[:, None], self.expr_basis_t.reshape(len(v), 3, 383).transpose(0, 2, 1),
                                self.id_basis_t.reshape(len(v), 3, 253).transpose(0, 2, 1)], axis=1)
        out = basis[kept]
        source = basis[skin].reshape(len(skin), -1)
        where = np.full(len(v), -1)
        where[skin] = np.arange(len(skin))
        rows = np.flatnonzero(where[kept] >= 0)
        # Work box by box, with only the skin that is close enough to matter
        box = np.unique(np.floor(p[where[kept[rows]]] / 0.03).astype(int), axis=0, return_inverse=True)[1].reshape(-1)
        for b in range(box.max() + 1):
            part = rows[box == b]
            i = where[kept[part]]
            reach = 2.6 * float(sigma[i].max()) + 0.001
            j = np.flatnonzero(((p > p[i].min(0) - reach) & (p < p[i].max(0) + reach)).all(axis=1))
            d2 = np.maximum((p[i] ** 2).sum(1)[:, None] + (p[j] ** 2).sum(1) - 2.0 * p[i] @ p[j].T, 0.0)
            w = np.exp(-d2 / (2.0 * sigma[i, None] ** 2)) + (i[:, None] == j) * 1e-6
            w[(side[i, None] * side[None, j]) < 0] = 0.0
            out[part] = ((w / w.sum(1, keepdims=True)).astype(np.float32) @ source[j]).reshape(len(part), -1, 3)
        self.template_verts = np.ascontiguousarray(out[:, 0])
        self.expr_basis_t = np.ascontiguousarray(out[:, 1:384].transpose(0, 2, 1).reshape(-1, 383))
        self.id_basis_t = np.ascontiguousarray(out[:, 384:].transpose(0, 2, 1).reshape(-1, 253)) * IDENTITY
        self.joint_id_basis = self.joint_id_basis * IDENTITY

    def _reshape_skin(self, v: np.ndarray) -> np.ndarray:
        """Wider face, apple cheeks, short chin and thin neck, with room for the large eyes."""
        if not self.cartoon:
            return v
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        skull = _smooth(0.24, 0.35, y)
        neck = 1.0 - _smooth(0.13, 0.19, y)
        out = v.copy()
        out[:, 0] += x * (0.17 + 0.06 * skull - 0.42 * neck)
        out[:, 1] += -0.10 * skull * (y - 0.27) + 0.20 * np.clip(0.215 - y, 0.0, 0.035) * _smooth(0.03, 0.09, z)
        out[:, 2] += (z - 0.01) * (0.07 * skull - 0.25 * neck)
        front = _smooth(0.05, 0.085, z)
        apple = np.exp(-(((np.abs(x) - 0.040) / 0.0165) ** 2 + ((y - 0.260) / 0.0145) ** 2)) * front
        out[:, 0] += np.sign(x) * 0.0030 * apple
        out[:, 2] += 0.0095 * apple
        # Tuck GNM's own eye opening behind the larger eyeball
        side = np.sign(x)
        dx, dy = out[:, 0] - side * 0.0375, out[:, 1] - 0.3030
        pull = (1.0 - _smooth(0.013, 0.036, np.hypot(dx, dy))) * front
        out[:, 0] -= pull * (0.45 * dx + side * 0.0080)
        out[:, 1] -= pull * 0.45 * dy
        # A wider mouth with a hint of a smile at rest
        out[:, 0] += 0.24 * x * np.exp(-((x / 0.036) ** 4 + ((y - 0.230) / 0.016) ** 4)) * front
        out[:, 1] += 0.0080 * np.exp(-(((np.abs(x) - 0.026) / 0.011) ** 2 + ((y - 0.232) / 0.012) ** 2)) * front
        if self._brow_fit is not None:
            # GNM's sockets and frown lines give way to one smooth surface that the large eyes sit in
            i = np.flatnonzero((out[:, 1] > 0.255) & (out[:, 1] < 0.36) & (np.abs(out[:, 0]) < 0.09) & (z > 0.030))
            w = 1.0 - _smooth(1.15, 1.85, self._socket_distance(out[i]))
            out[i, 2] += w * (self._brow_terms(out[i]) @ self._brow_fit - out[i, 2])
        return out

    @staticmethod
    def _socket_distance(p: np.ndarray) -> np.ndarray:
        """Distance from the eyes and the space between them, in eye radii."""
        beside = 0.72 * np.maximum(np.abs(p[:, 0]) - EYE_X, 0.0)  # reaches further towards the temples
        return np.hypot(beside, p[:, 1] - EYE_Y) / EYE_RADIUS

    @staticmethod
    def _brow_terms(p: np.ndarray) -> np.ndarray:
        x2, y = (p[:, 0] / 0.05) ** 2, (p[:, 1] - EYE_Y) / 0.05
        return np.stack([np.ones_like(y), x2, x2 * x2, y, y * y, x2 * y], axis=1)

    def _fit_brow(self, groups: dict[str, np.ndarray]) -> None:
        """Fits a smooth surface through the forehead, temples and cheeks around the eyes."""
        p = self._reshape_skin(self.template_verts)
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        use = (groups["skin_exterior"] > 0.5) & (y > 0.262) & (y < 0.365) & (x < 0.082) & (z > 0.035)
        use &= (self._socket_distance(p) > 1.35) & ~((x < 0.024) & (y < 0.300))
        self._brow_fit = np.linalg.lstsq(self._brow_terms(p[use]), z[use], rcond=None)[0].astype(np.float32)
        depth = float((self._brow_terms(np.array([[EYE_X, EYE_Y, 0.0]])) @ self._brow_fit)[0])
        self._eye_center = np.array([EYE_X, EYE_Y, depth - 0.30 * EYE_RADIUS], dtype=np.float32)

    @staticmethod
    def _lid_edge(groups: dict[str, np.ndarray], tris: np.ndarray) -> np.ndarray:
        """Vertices along the edges of the eyelids."""
        socket = groups["eye_sockets"] > 0.5
        edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        return np.unique(edges[socket[edges[:, 0]] & ~socket[edges[:, 1]]][:, 1])

    def _measure_lids(self, edge: np.ndarray) -> None:
        """Picks the middle of each lid, whose distance says how far the tracked eye is open."""
        self._lid_mid = []
        for k in (2, 3):
            rel = self.template_verts[edge] - self.template_joints[k]
            near = np.abs(rel[:, 0]) < 0.0055
            split = np.median(rel[near, 1])
            self._lid_mid.append((edge[near & (rel[:, 1] > split)], edge[near & (rel[:, 1] <= split)]))
        self._lid_gap = [self._gap(self.template_verts, k) for k in range(2)]

    def _gap(self, verts: np.ndarray, eye: int) -> float:
        upper, lower = self._lid_mid[eye]
        return float(verts[upper, 1].mean() - verts[lower, 1].mean())

    def reshape(self, verts: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        head = self._reshape_skin(verts)
        n = len(head)
        if self._out is None:  # reused, because the clothes never change
            self._out = np.concatenate([head, self._static])
        out = self._out
        out[:n] = head
        new_joints = joints.copy()
        for eye, (ball, lids) in enumerate(self._eye_parts):
            center = self._eye_center * (1 - 2 * eye, 1, 1) + (joints[2 + eye] - self.template_joints[2 + eye])
            new_joints[2 + eye] = center
            out[ball] = self._static[ball.start - n : ball.stop - n] + center
            openness = self._gap(verts, eye) / self._lid_gap[eye]
            for sl, shape, normals, angles in lids:
                turn = _turn(float(np.interp(openness, OPENNESS, angles)))
                out[sl] = shape @ turn + center
                self.part_normals[sl] = normals @ turn
        moved = head - self._rest
        for sl, idx, weights, ids, gain in self._binds:
            shift = (weights[:, :, None] * moved[idx]).sum(axis=1)[ids] * gain
            out[sl] = self._static[sl.start - n : sl.stop - n] + shift
        for sl, parent, roots in self._hairs:
            shift = out[parent] - self._static[parent.start - n : parent.stop - n]
            out[sl] = self._static[sl.start - n : sl.stop - n] + shift.take(roots, axis=0)
        return out, new_joints

    @staticmethod
    def _aged(v: np.ndarray, groups: dict[str, np.ndarray]) -> np.ndarray:
        """GNM's average face with fuller cheeks, a rounder nose and soft bags under the eyes."""
        outer = groups["skin_exterior"] > 0.5
        x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
        front = outer * _smooth(0.05, 0.085, z)
        cheek = np.exp(-(((x - 0.043) / 0.018) ** 2 + ((y - 0.266) / 0.015) ** 2)) * front
        bag = np.exp(-(((x - 0.031) / 0.014) ** 2 + ((y - 0.2885) / 0.0045) ** 2)) * front
        nose = np.exp(-((x / 0.022) ** 4 + ((y - 0.260) / 0.014) ** 2)) * np.clip(groups["nose_region"], 0, 1)
        out = v.copy()
        out[:, 0] += v[:, 0] * 0.16 * nose + np.sign(v[:, 0]) * 0.0022 * cheek
        out[:, 2] += 0.0040 * cheek + 0.0014 * bag + 0.0022 * nose
        # The bust narrows to a neck that fits inside the collar
        r = np.hypot(v[:, 0], v[:, 2] + 0.010)
        fit = 0.060 + 0.8 * np.maximum(y - 0.150, 0.0)
        low = y < 0.175
        out[low, 0] *= np.minimum(1.0, fit / r)[low]
        out[low, 2] = (out[low, 2] + 0.010) * np.minimum(1.0, fit / r)[low] - 0.010
        return out

    def _skin_material(self, groups: dict[str, np.ndarray], head: np.ndarray) -> np.ndarray:
        uv = np.zeros((len(head), 2), dtype=np.float32)
        if not self.cartoon:
            uv[:] = np.stack([-1.2 - head[:, 0], head[:, 1]], axis=1)  # old skin
            for name, rough in (("eyes", 0.12), ("teeth", 0.25), ("gums", 0.35), ("tongue", 0.40)):
                uv[groups[name] > 0.5] = (rough, 0.0)
        return uv

    # -- parts -----------------------------------------------------------------------------------

    def _add(self, verts, tris, color, joint: int | None, uv=(0.52, 0.0), normals=None) -> slice:
        """`uv` is (roughness, 0), or for fur (1 + position across, position along) the strands in metres."""
        n = len(verts)
        verts, tris = np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int64)
        sl = slice(self._count, self._count + n)
        self.parts.append((joint, sl))
        self._parts_n.append(_normals(verts, tris) if normals is None else normals)
        self._parts_v.append(verts)
        self._parts_t.append(tris + self._count)
        self._parts_c.append(np.broadcast_to(np.asarray(color, dtype=np.float32), (n, 3)))
        self._parts_uv.append(np.broadcast_to(np.asarray(uv, dtype=np.float32), (n, 2)))
        self._count += n
        return sl

    def _bind(self, sl: slice, points: np.ndarray, ids: np.ndarray | slice, candidates: np.ndarray, k: int, gain=1.0) -> None:
        """Makes vertex `i` of `sl` follow the `k` candidates nearest to `points[ids[i]]`."""
        d = np.linalg.norm(points[:, None] - self._rest[candidates][None], axis=2)
        near = np.argpartition(d, k, axis=1)[:, :k]
        w = 1.0 / (np.take_along_axis(d, near, 1) + 0.002)
        w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        self._binds.append((sl, candidates[near], w, ids, np.asarray(gain, dtype=np.float32)))

    def _add_hairs(self, parent: slice, count: int, length: float, flow: np.ndarray, lift: float = 0.45,
                   where: np.ndarray | None = None, width: float = 0.0008, wave: float = 0.0) -> None:
        """Thin loose hairs that grow out of the last added part along `flow` and move with it."""
        verts, normals, tris = self._parts_v[-1], self._parts_n[-1], self._parts_t[-1] - parent.start
        area = np.linalg.norm(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]), axis=1)
        if where is not None:
            area = area * where[tris].all(axis=1)
        roots = tris[self._rng.choice(len(tris), count, p=area / area.sum()), 0]
        p, nrm = verts[roots], normals[roots]
        jitter = self._rng.normal(size=(count, 3)) * 0.28
        direction = flow[roots] * (1.0 - lift) + nrm * lift + jitter * (0.4 + lift)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
        side = np.cross(direction, nrm)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        size = length * self._rng.uniform(0.55, 1.25, (count, 1))
        p = p + side * self._rng.uniform(-0.0025, 0.0025, (count, 1)) - nrm * 0.0012
        v = np.stack([p - side * width / 2, p + side * width / 2, p + direction * size + nrm * 0.0010], axis=1).reshape(-1, 3)
        i = np.arange(count * 3).reshape(-1, 3)
        shade = np.asarray(FUR) * self._rng.uniform(0.86, 1.03, (count, 1))
        k = 3
        if wave:  # hair in locks that swing to one side and back
            k = 5
            lock = np.sin(210.0 * p[:, :1] + 90.0 * p[:, 1:2]) + 0.6 * np.sin(95.0 * p[:, :1] - 160.0 * p[:, 1:2] + 1.0)
            swing = side * wave * size * lock
            mid = p + direction * size * 0.5 + swing + nrm * 0.0012
            end = p + direction * size - 0.35 * swing + nrm * 0.0004
            v = np.stack([p - side * width / 2, p + side * width / 2, mid - side * width * 0.4, mid + side * width * 0.4, end], axis=1).reshape(-1, 3)
            i = (np.arange(count)[:, None, None] * 5 + np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]])).reshape(-1, 3)
            shade = np.asarray(OLD_FUR) * self._rng.uniform(0.80, 1.06, (count, 1)) * (1.0 + 0.05 * lock)
        up = (nrm + 0.25 * jitter)
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        sl = self._add(v, np.concatenate([i, i[:, [0, 2, 1]]]), np.repeat(shade, k, axis=0), self.parts[-1][0], (MATTE, 0.0),
                       np.repeat(up, k, axis=0).astype(np.float32))
        self._hairs.append((sl, parent, np.repeat(roots, k)))

    def _skin_colors(self, groups: dict[str, np.ndarray], head: np.ndarray, plain: np.ndarray) -> np.ndarray:
        x, y, z = head[:, 0], head[:, 1], head[:, 2]
        col = np.tile(np.array(SKIN, dtype=np.float32), (len(head), 1))

        def mix(rgb, w):
            nonlocal col
            col = col * (1 - w[:, None]) + np.asarray(rgb, dtype=np.float32) * w[:, None]

        outer = groups["skin_exterior"] > 0.5
        if not self.cartoon:
            col = np.power(plain, 1 / 2.2)  # GNM's own colours, with warmer skin
            mix((0.86, 0.60, 0.50), 0.90 * outer * (1 - np.clip(groups["upper_lip"] + groups["lower_lip"], 0, 1)))
            inner = np.clip(groups["skin"], 0, 1) * ~outer * (np.abs(x) < 0.02) * (y > 0.24) * (y < 0.29)
            mix((0.45, 0.20, 0.16), inner)  # nostrils
            for sx in (-1, 1):
                mix((0.86, 0.36, 0.32), 0.42 * np.exp(-(((x - sx * 0.045) / 0.016) ** 2 + ((y - 0.268) / 0.013) ** 2)) * outer * _smooth(0.03, 0.07, z))
            mix(BLUSH, 0.42 * np.exp(-((x / 0.014) ** 2 + ((y - 0.262) / 0.013) ** 2)) * outer * _smooth(0.115, 0.135, z))
            mix(BLUSH, 0.22 * np.clip(groups["ears"], 0, 1))
            mix(FUR, _smooth(0.235, 0.250, y) * (1 - _smooth(-0.010, 0.004, z)) * outer * (1 - np.clip(3 * groups["ears"], 0, 1)))
            mix(FUR, (1 - _smooth(0.158, 0.172, y)) * outer)
            mix((0.33, 0.45, 0.52), 0.8 * np.clip(groups["irises"] - groups["pupils"], 0, 1))
            mix((0.93, 0.89, 0.86), 0.8 * np.clip(groups["scleras"], 0, 1))
            return col.astype(np.float32)
        mix(SKIN_LIGHT, 0.6 * _smooth(0.31, 0.34, y) * _smooth(0.05, 0.1, z))
        for sx in (-1, 1):
            mix(BLUSH, 0.72 * np.exp(-(((x - sx * 0.050) / 0.0170) ** 2 + ((y - 0.261) / 0.0135) ** 2)) * _smooth(0.03, 0.07, z))
        mix(BLUSH, 0.28 * np.clip(groups["ears"], 0, 1))
        mix(FUR, _smooth(0.235, 0.250, y) * (1 - _smooth(-0.010, 0.004, z)) * outer * (1 - np.clip(3 * groups["ears"], 0, 1)))
        mix(FUR, (1 - _smooth(0.158, 0.172, y)) * outer)
        mix(LIPS, 0.28 * np.clip(groups["upper_lip"] + groups["lower_lip"], 0, 1))
        mix((0.34, 0.06, 0.07), np.clip(groups["mouth_sock"], 0, 1))
        mix((0.88, 0.30, 0.30), np.clip(groups["tongue"], 0, 1))
        return col.astype(np.float32)

    def _add_eyes(self) -> None:
        unit, eye_tris, col = _eyeball()
        for joint in (2, 3):
            out = math.radians(5.0 if joint == 2 else -5.0)  # eyes this close together would look crossed
            turned = unit @ np.array([[math.cos(out), 0, -math.sin(out)], [0, 1, 0], [math.sin(out), 0, math.cos(out)]])
            ball = self._add(turned * EYE_RADIUS, eye_tris, col, joint, uv=(0.25, 0.0))
            lids = []
            for radius, sign, reach, angles in ((1.075, 1.0, 140.0, UPPER_LID), (1.050, -1.0, 100.0, LOWER_LID)):
                # A slice of a sphere whose edge runs from one corner of the eye to the other
                s = np.radians(np.linspace(-89.0, 89.0, 33))[None, :]
                a = sign * np.radians(np.concatenate([[0.0, 0.0, 1.5, 4.0], np.linspace(10.0, reach, 14)]))[:, None]
                rad = np.concatenate([[0.985, radius - 0.018, radius - 0.004, radius], np.full(14, radius)])[:, None] * EYE_RADIUS
                d = np.stack([np.sin(s) * np.ones_like(a), np.cos(s) * np.sin(a), np.cos(s) * np.cos(a)], axis=-1)
                v = (d * rad[..., None]).reshape(-1, 3)
                r, c = np.meshgrid(np.arange(17), np.arange(32), indexing="ij")
                i = (r * 33 + c).reshape(-1)
                f = np.stack([i, i + 33, i + 1, i + 1, i + 33, i + 34], axis=1).reshape(-1, 3)
                n = d.reshape(-1, 3).astype(np.float32)
                facing = np.einsum("ij,ij->", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), n[f[:, 0]])
                sl = self._add(v, f if facing > 0 else f[:, [0, 2, 1]], LID, 1, normals=n)
                lids.append((sl, v.astype(np.float32), n, angles))
                if sign > 0:
                    s = np.radians(np.linspace(-68.0, 68.0, 30))
                    path = np.stack([np.sin(s), 0 * s, np.cos(s)], axis=1) * EYE_RADIUS * 1.075
                    v, f, _ = _tube(path, 0.0002 + 0.0011 * np.cos(s * 1.3), cols=8)
                    f = _outward(v, f)
                    n = _normals(v, f).astype(np.float32)
                    lids.append((self._add(v, f, LASH, 1, normals=n), v.astype(np.float32), n, angles))
            self._eye_parts.append((ball, lids))

    def _add_teeth(self, teeth: np.ndarray) -> None:
        """One smooth white band instead of separate realistic teeth."""
        a = np.linspace(-1.05, 1.05, 26)
        path = np.stack([0.0235 * np.sin(a), np.full(26, teeth[:, 1].mean() - 0.0015),
                         teeth[:, 2].max() - 0.026 * (1 - np.cos(a)) - 0.004], axis=1)
        path = self._reshape_skin(path)
        v, f, _ = _tube(path, 0.0058 * np.clip(np.cos(a * 1.35), 0.02, 1) ** 0.3, cols=14, flat=0.42)
        self._add(v, _outward(v, f), (1.0, 0.985, 0.95), 1, uv=(0.3, 0.0))

    def _add_brows(self, groups) -> None:
        rest = self._rest
        front = np.flatnonzero((groups["skin_exterior"] > 0.5) & (rest[:, 2] > 0.06) & (rest[:, 1] > 0.315))
        n, cols = 26, 14
        t = np.linspace(0, 1, n)
        for sx in (1.0, -1.0):
            if self.cartoon:
                px, py, size = 0.0095 + 0.0500 * t, 0.3425 + 0.0080 * np.sin(np.pi * (0.05 + 0.75 * t)) - 0.0110 * t**2, 0.0092
            else:
                px, py, size = 0.0110 + 0.0430 * t, 0.3190 + 0.0075 * np.sin(np.pi * (0.05 + 0.75 * t)) - 0.0060 * t**2, 0.0050
            px = sx * px
            near = front[np.argmin((rest[front, 0][None] - px[:, None]) ** 2 + (rest[front, 1][None] - py[:, None]) ** 2, axis=1)]
            pz = np.convolve(np.pad(rest[near, 2], 4, mode="edge"), np.ones(9) / 9, mode="valid") + 0.5 * size
            path = np.stack([px, py, pz], axis=1)
            v, f, ids = _tube(path, size * np.sin(np.pi * np.clip(0.10 + 0.88 * t**0.8, 0, 0.985)) ** 0.6, cols=cols, flat=0.8)
            sl = self._add(v, _outward(v, f), FUR, 1, uv=self._strands(path, ids, cols, 0.009))
            self._bind(sl, path, ids, front, 14, gain=(1.1, 1.4, 1.0))
            flow = np.gradient(path, axis=0)
            flow = flow / np.linalg.norm(flow, axis=1, keepdims=True) + [0.0, 0.25, 0.0]
            if self.cartoon:
                self._add_hairs(sl, 420, 0.0100, flow[ids], lift=0.32)
            else:
                self._add_hairs(sl, 500, 0.0110, flow[ids], lift=0.38, width=0.0005, wave=0.12)

    @staticmethod
    def _strands(path: np.ndarray, ids: np.ndarray, cols: int, radius: float) -> np.ndarray:
        """Fur coordinates for a tube whose hair runs along it."""
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        around = np.abs(np.linspace(-1.0, 1.0, cols, endpoint=False)) * math.pi * radius
        return np.stack([1.0 + np.tile(around, len(path)), along[ids]], axis=1)

    def _add_nose(self, groups) -> None:
        skin = np.flatnonzero(groups["nose_region"] > 0.3)
        tip = self._rest[skin[np.argmax(self.template_verts[skin, 2])]]
        for x, y, z, size in ((0.0, 0.0030, 0.0050, (0.0205, 0.0175, 0.0200)), (0.0125, -0.0030, -0.0035, (0.0088, 0.0080, 0.0105)),
                              (-0.0125, -0.0030, -0.0035, (0.0088, 0.0080, 0.0105))):
            center = np.array([x, tip[1] + y, tip[2] + z])
            v, f = _ellipsoid(center, size, 24, 32)
            red = (0.60 * _smooth(0.000, 0.026, v[:, 2] - tip[2]))[:, None]
            col = np.asarray(NOSE) * (1 - red) + np.asarray(NOSE_TIP) * red
            self._bind(self._add(v, _outward(v, f), col, 1, uv=(0.50, 0.0)), center[None], np.zeros(len(v), int), skin, 20)

    def _add_fur(self, skin: np.ndarray, angles: np.ndarray, top: np.ndarray, bottom: np.ndarray, floor: float,
                 thick: np.ndarray, hairs: int, length: float, rows: int = 34) -> None:
        """A layer of hair around the head, between the heights `top` and `bottom` at each angle."""
        rest, axis = self._rest, 0.025
        a0 = np.arctan2(rest[skin, 0], rest[skin, 2] - axis)
        dist = np.hypot(rest[skin, 0], rest[skin, 2] - axis)
        n, back = len(angles), 7

        def surface(y: np.ndarray) -> np.ndarray:
            turn = np.angle(np.exp(1j * (angles[:, None] - a0)))
            w = np.exp(-((turn * 0.08) ** 2 + (np.maximum(y, floor + 0.026)[:, None] - rest[skin, 1]) ** 2) / (2 * 0.007**2)) + 1e-12
            return (w @ dist) / w.sum(1)

        def ring(y: np.ndarray, rad: np.ndarray) -> np.ndarray:
            return np.stack([rad * np.sin(angles), y, axis + rad * np.cos(angles)], axis=1)

        verts = []
        for t in np.linspace(0.0, 1.0, rows):
            y = top + (bottom - top) * t
            body = np.sin(np.pi * min(1.0, 0.09 + 0.87 * t**0.85)) ** 0.62
            wave = 1.0 + 0.055 * np.sin(9.0 * angles + 1.6 * np.sin(4.0 * t + 2.0 * angles)) * min(1.0, 2.5 * t)
            verts.append(ring(y, surface(y) * (1.0 - 0.20 * _smooth(0.70, 1.0, np.array(t))) + thick * body * wave + 0.001))
        for t in np.linspace(1.0, 0.0, back):  # and back up behind it
            y = top + (bottom - top) * t
            verts.append(ring(y, surface(y) * (1.0 - 0.38 * t) - 0.006))
        v = np.stack(verts, axis=1)
        flow = np.gradient(v, axis=1)
        flow /= np.linalg.norm(flow, axis=2, keepdims=True) + 1e-9
        along = np.cumsum(np.linalg.norm(np.diff(v, axis=1, prepend=v[:, :1]), axis=2), axis=1)
        uv = np.stack([np.broadcast_to(1.0 + (angles - angles[0])[:, None] * 0.11, along.shape), along], axis=2).reshape(-1, 2)
        v = v.reshape(-1, 3)
        base = v.copy()
        base[:, 1] = np.maximum(base[:, 1], floor)
        sl = self._add(v, _outward(v, _grid(n, len(verts))), FUR, 1, uv=uv)
        self._bind(sl, base, slice(None), skin, 10)
        outside = np.tile(np.arange(len(verts)) < rows, n)
        self._add_hairs(sl, hairs, length, flow.reshape(-1, 3), lift=0.30, where=outside,
                        **({} if self.cartoon else {"width": 0.0009, "wave": 0.16}))

    def _add_beard(self, groups) -> None:
        """A full round beard that moves with the jaw and joins the hair, and a moustache on the upper lip."""
        rest = self._rest
        outer = (groups["skin_exterior"] > 0.5) & (groups["ears"] < 0.1)
        jaw = np.flatnonzero(outer & (rest[:, 1] > 0.180) & (rest[:, 1] < 0.345) & (rest[:, 2] > 0.0)
                             & (groups["upper_lip_region"] < 0.3) & (groups["nose_region"] < 0.3))
        lip = rest[groups["lower_lip"] > 0.5, 1].min()
        full = 1.0 if self.cartoon else 0.82
        u = np.linspace(-1.0, 1.0, 110)
        au = np.abs(u)
        top = lip - 0.011 + 0.030 * _smooth(0.06, 0.50, au) + 0.098 * _smooth(0.52, 0.95, au)
        bottom = 0.064 + 0.118 * au**3.4
        if not self.cartoon:  # a natural beard ends in uneven locks
            bottom = 0.080 + 0.104 * au**2.6 + 0.0045 * np.sin(17.0 * u) + 0.0030 * np.sin(41.0 * u + 1.0)
        self._add_fur(jaw, u * 1.50, top, bottom, 0.203, full * (0.054 - 0.012 * _smooth(0.30, 0.65, au) - 0.014 * _smooth(0.75, 1.0, au)),
                      *((7000, 0.0130) if self.cartoon else (9500, 0.0230)))

        back = np.flatnonzero(outer & (rest[:, 1] > 0.185) & (rest[:, 1] < 0.345) & (rest[:, 2] < 0.02))
        a = np.linspace(1.80, 2 * math.pi - 1.80, 60)
        self._add_fur(back, a, np.full(60, 0.325), np.full(60, 0.200), 0.190, 0.0190 * np.clip(6 * np.sin(np.linspace(0, np.pi, 60)), 0.05, 1),
                      *((1300, 0.0130) if self.cartoon else (1600, 0.0200)), rows=18)

        lips = np.flatnonzero((groups["upper_lip_region"] > 0.5) & (groups["upper_lip"] < 0.3))
        mid = rest[lips].mean(0)
        n, cols = 36, 20
        t = np.linspace(0.0, 1.0, n)
        for sx in (1.0, -1.0):
            x = full * (-0.003 + 0.078 * t)
            y = mid[1] + (0.0155 if self.cartoon else 0.0105) - 0.0165 * np.sin(np.pi * 0.62 * t) + (0.0190 if self.cartoon else 0.0030) * t**3.5
            z = rest[lips, 2].max() + 0.007 - 0.12 * x - 4.0 * x**2
            path = np.stack([sx * x, y, z], axis=1)
            v, f, ids = _tube(path, (0.0128 if self.cartoon else 0.0088) * np.sin(np.pi * np.clip(0.26 + 0.73 * t**1.1, 0, 0.992)) ** 0.7, cols=cols, flat=0.95)
            sl = self._add(v, _outward(v, f), FUR, 1, uv=self._strands(path, ids, cols, 0.012))
            self._bind(sl, path, ids, lips, 14)
            flow = np.gradient(path, axis=0)
            flow /= np.linalg.norm(flow, axis=1, keepdims=True)
            if self.cartoon:
                self._add_hairs(sl, 900, 0.0130, flow[ids], lift=0.20)
            else:
                self._add_hairs(sl, 1700, 0.0190, flow[ids] + [0.0, -0.18, 0.0], lift=0.18, width=0.0007, wave=0.10)

    def _skull_surface(self, groups):
        """Distance from the middle of the skull to its surface, for any direction."""
        v = self.template_verts
        v = self._reshape_skin(v[(groups["skin_exterior"] > 0.5) & (groups["ears"] < 0.05) & (v[:, 1] > 0.26)])
        c = np.array([0.0, 0.325, 0.0])
        dist = np.linalg.norm(v - c, axis=1)
        dirs = (v - c) / dist[:, None]

        def at(direction: np.ndarray, gap: float) -> np.ndarray:
            w = np.exp((direction @ dirs.T - 1.0) / 0.012)
            return c + direction * ((w @ dist) / w.sum(1) + gap)[:, None]

        return at

    def _add_hat(self, groups, at) -> None:
        skull = np.flatnonzero((groups["skin_exterior"] > 0.5) & (groups["ears"] < 0.05) & (self._rest[:, 1] > 0.30))
        cols, rows = 60, 40
        u = np.linspace(0, 2 * math.pi, cols, endpoint=False)
        high = 19.0 if self.cartoon else 15.5
        e = np.radians(11.0 + high * np.cos(u) - 2.0 * np.cos(2 * u))  # high in front, low behind
        rim = at(np.stack([np.cos(e) * np.sin(u), np.sin(e), np.cos(e) * np.cos(u)], axis=-1), 0.0110)

        # Red cloth: the rim shrinks along a curve that rises, bends over and hangs down on one side
        c0 = rim.mean(0)
        curve = np.stack([c0, c0 + [0.0, 0.105, -0.020], c0 + [0.140, 0.135, -0.035], c0 + [0.185, -0.055, -0.005]])
        t = np.linspace(0.0, 1.0, rows)[:, None]
        path = (1 - t) ** 3 * curve[0] + 3 * t * (1 - t) ** 2 * curve[1] + 3 * t**2 * (1 - t) * curve[2] + t**3 * curve[3]
        tan = np.gradient(path, axis=0)
        tan[:, 2] = 0.0
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        off = rim - c0
        size = (1.0 - 0.90 * t**0.85) * (1.0 + 0.16 * np.sin(np.pi * np.clip(t * 2.2, 0, 1)))
        folds = 1.0 + 0.050 * np.sin(np.pi * t) * np.sin(3 * u[None] + 9 * t) + 0.030 * np.sin(24 * t + np.cos(u)[None]) * _smooth(0.25, 0.5, t)
        k = size * folds
        cloth = np.empty((rows, cols, 3))
        cloth[..., 0] = path[:, None, 0] + k * (off[None, :, 0] * tan[:, None, 1] + off[None, :, 1] * tan[:, None, 0])
        cloth[..., 1] = path[:, None, 1] + k * (-off[None, :, 0] * tan[:, None, 0] + off[None, :, 1] * tan[:, None, 1])
        cloth[..., 2] = path[:, None, 2] + k * off[None, :, 2]
        v = cloth.reshape(-1, 3)
        self._bind(self._add(v, _outward(v, _grid(rows, cols)), RED, 1, uv=(MATTE, 0.0)), rim, np.tile(np.arange(cols), rows),
                   skull, 10, gain=np.repeat(1 - t, cols, axis=0))

        self._bind(self._add_fluffy_ring(rim, 0.0265, 0.74, 3000 if self.cartoon else 5000, bind=True), rim, np.repeat(np.arange(cols), 18), skull, 10)
        tip = path[-1] + [0.0, -0.018, 0.0]
        v, f = _ellipsoid(tip, (0.030, 0.030, 0.030), 24, 34)
        uv = np.stack([1.0 + np.abs(np.tile(np.linspace(-1, 1, 34, endpoint=False), 24)) * 0.09, v[:, 1]], axis=1)
        sl = self._add(v, _outward(v, f), FUR, 1, uv=uv)
        self._add_fluff(sl, 1300 if self.cartoon else 2200, np.zeros_like(v))

    def _add_fluffy_ring(self, path: np.ndarray, radius: float, flat: float, hairs: int, bind: bool = False) -> slice:
        n, cols = len(path), 18
        v, f, ids = _tube(path, np.full(n, radius), closed=True, cols=cols, flat=flat)
        lump = 1 + 0.04 * np.sin(5 * ids * 2 * math.pi / n * 2 + 2 * np.sin(np.tile(np.arange(cols), n)))
        v = path[ids] + (v - path[ids]) * lump[:, None]
        across = np.abs(ids / n * 2 - 1) * n * float(np.linalg.norm(path[1] - path[0]))
        uv = np.stack([1.0 + across / 2, np.tile(np.arange(cols), n) * 0.004], axis=1)
        joint = 1 if bind else None
        sl = self._add(v, _outward(v, f), FUR, joint, uv=uv)
        self._add_fluff(sl, hairs, np.zeros_like(v))
        return sl

    def _add_fluff(self, sl: slice, hairs: int, flow: np.ndarray) -> None:
        if self.cartoon:
            self._add_hairs(sl, hairs, 0.0060, flow, lift=0.8)
        else:
            self._add_hairs(sl, hairs, 0.0130, flow, lift=0.62, width=0.0010, wave=0.22)

    def _add_glasses(self, groups) -> None:
        """Round wire glasses that sit low on the nose and move with it."""
        rest = self._rest
        nose = np.flatnonzero((groups["skin_exterior"] > 0.5) & (np.abs(rest[:, 0]) < 0.010) & (np.abs(rest[:, 1] - 0.288) < 0.008) & (rest[:, 2] > 0.1))
        u = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        t = np.linspace(-1.0, 1.0, 14)
        wires = [(np.stack([0.0130 * t, 0.2925 + 0.0040 * (1 - t**2), 0.1385 + 0.0035 * (1 - t**2)], axis=1), False)]
        for sx in (1.0, -1.0):
            x, y = 0.0315 + 0.0186 * np.cos(u), 0.2910 + 0.0170 * np.sin(u)
            wires.append((np.stack([sx * x, y, 0.1385 - 2.2 * np.maximum(x - 0.013, 0.0) ** 2], axis=1), True))
            s = np.linspace(0.0, 1.0, 24)
            wires.append((np.stack([sx * (0.0500 + 0.0330 * s**0.45), 0.2945 + 0.0065 * s, 0.1355 - 0.1200 * s], axis=1), False))
        middle = np.array([[0.0, 0.288, rest[nose, 2].max()]])
        for path, closed in wires:
            v, f, _ = _tube(path, np.full(len(path), 0.00085), closed=closed, cols=8, up=(0, 0, 1) if closed else (0, 1, 0))
            self._bind(self._add(v, _outward(v, f), GOLD, 1, uv=(0.24, 0.0)), middle, np.zeros(len(v), int), nose, 12)

    def _add_clothes(self) -> None:
        v, f = _ellipsoid((0.0, -0.004, -0.010), (0.185, 0.124, 0.125), 24, 48)
        self._add(v, _outward(v, f), RED, None, uv=(MATTE, 0.0))
        if not self.cartoon:  # a wide fur collar over the shoulders
            v, f = _ellipsoid((0.0, 0.058, -0.008), (0.156, 0.068, 0.130), 30, 60)
            uv = np.stack([1.0 + np.abs(np.tile(np.linspace(-1, 1, 60, endpoint=False), 30)) * 0.45, v[:, 1]], axis=1)
            sl = self._add(v, _outward(v, f), FUR, None, uv=uv)
            down = np.stack([0.3 * v[:, 0], np.full(len(v), -0.06), 0.3 * v[:, 2]], axis=1)
            self._add_hairs(sl, 5000, 0.0155, down / np.linalg.norm(down, axis=1, keepdims=True), lift=0.45, where=v[:, 1] > 0.055, width=0.0011, wave=0.22)
        u = np.linspace(0, 2 * math.pi, 60, endpoint=False)
        self._add_fluffy_ring(np.stack([0.078 * np.sin(u), 0.116 - 0.010 * np.cos(u), -0.010 + 0.074 * np.cos(u)], axis=1), 0.0250, 1.0, 1200)
