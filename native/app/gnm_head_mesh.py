"""
Direct evaluator & Linear Blend Skinning (LBS) driver for Google's official
GNM v4.0 parametric head model (`v4_0/gnm_head.npz`, Apache 2.0).

Drives all 17,821 vertices (35,324 triangles) directly from the full 383-dim
PCA expression vector and optional 253-dim identity vector — completely bypassing
the 383 -> 68 OpenXR mapper bottleneck for maximum facial expressiveness.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .math3d import quat_identity, quat_slerp, quat_to_mat3, quat_to_rotvec, rotvec_to_quat
from .trt_runtime import default_cache_root


def default_gnm_head_npz_path() -> Path:
    return default_cache_root() / "gnm_head_model" / "v4_0" / "gnm_head.npz"


def _build_vertex_colors(vertex_groups: np.ndarray, group_names: list[str]) -> np.ndarray:
    """Assign clean anatomical linear PBR vertex colors from GNM v4 semantic vertex groups."""
    name_to_idx = {n: i for i, n in enumerate(group_names)}
    v_cnt = vertex_groups.shape[1]

    def g(name: str) -> np.ndarray:
        idx = name_to_idx.get(name)
        if idx is None:
            return np.zeros(v_cnt, dtype=np.float32)
        return np.clip(vertex_groups[idx].astype(np.float32), 0.0, 1.0)

    # Author in sRGB for readability, then convert to linear (shader applies ACES + 1/2.2)
    col = np.tile(np.array([0.80, 0.68, 0.61], dtype=np.float32), (v_cnt, 1))

    # Subtle natural lip tint (omit blocky brow_region mask so sculpted creases shine cleanly)
    lips = np.clip(g("upper_lip") + g("lower_lip"), 0.0, 1.0)[:, None]
    col = col * (1.0 - 0.55 * lips) + np.array([0.66, 0.36, 0.38], dtype=np.float32) * (0.55 * lips)

    # Deep mouth cavity interior
    mouth_sock = g("mouth_sock")[:, None]
    col = col * (1.0 - mouth_sock) + np.array([0.14, 0.04, 0.05], dtype=np.float32) * mouth_sock

    # Internal anatomy
    gums = g("gums")[:, None]
    col = col * (1.0 - gums) + np.array([0.74, 0.34, 0.36], dtype=np.float32) * gums

    teeth = g("teeth")[:, None]
    col = col * (1.0 - teeth) + np.array([0.95, 0.93, 0.87], dtype=np.float32) * teeth

    tongue = g("tongue")[:, None]
    col = col * (1.0 - tongue) + np.array([0.82, 0.34, 0.40], dtype=np.float32) * tongue

    # Eyes: sclera, iris, pupil (rendered cleanly once outer cornea shell is dropped)
    scleras = g("scleras")[:, None]
    col = col * (1.0 - scleras) + np.array([0.96, 0.95, 0.94], dtype=np.float32) * scleras

    irises = g("irises")[:, None]
    col = col * (1.0 - irises) + np.array([0.20, 0.44, 0.64], dtype=np.float32) * irises

    pupils = g("pupils")[:, None]
    col = col * (1.0 - pupils) + np.array([0.04, 0.04, 0.05], dtype=np.float32) * pupils

    col = np.clip(col, 0.0, 1.0)
    col_linear = np.power(col, 2.2)
    return np.ascontiguousarray(col_linear, dtype=np.float32)


class GnmHeadMeshModel:
    """Loaded immutable data for `gnm_head.npz`."""

    def __init__(self, npz_path: Path | None = None) -> None:
        self.path = Path(npz_path) if npz_path is not None else default_gnm_head_npz_path()
        if not self.path.exists():
            raise FileNotFoundError(f"GNM Head model not found: {self.path}")

        with np.load(self.path, allow_pickle=True) as d:
            self.name = "GNM Head (383-PCA)"
            self.template_verts = np.ascontiguousarray(d["template_vertex_positions"], dtype=np.float32)  # (V, 3)
            group_names = [str(x) for x in d["vertex_group_names"].tolist()]
            all_tris = np.ascontiguousarray(d["triangles"], dtype=np.uint32)  # (F, 3)
            # Drop the outer transparent cornea shell (`eye_exteriors`, 1,536 pure tris) so
            # opaque rendering reveals the real sclera, iris, and pupil (`eye_interiors`) behind it!
            if "eye_exteriors" in group_names:
                cornea_mask = d["vertex_groups"][group_names.index("eye_exteriors")] > 0.5
                keep = ~cornea_mask[all_tris].all(axis=1)
                self.triangles = np.ascontiguousarray(all_tris[keep], dtype=np.uint32)
            else:
                self.triangles = all_tris
            self.triangles_flat = np.ascontiguousarray(self.triangles.reshape(-1), dtype=np.uint32)
            self.triangles_mirrored_flat = np.ascontiguousarray(
                self.triangles[:, [0, 2, 1]].reshape(-1), dtype=np.uint32
            )
            self.num_verts = self.template_verts.shape[0]
            self.num_faces = self.triangles.shape[0]

            # Pre-transpose flattened bases (V*3, K) for fastest BLAS matvec (~2.2 ms)
            self.expr_basis_t = np.ascontiguousarray(
                d["expression_basis"].reshape(383, -1).T, dtype=np.float32
            )
            self.id_basis_t = np.ascontiguousarray(
                d["vertex_identity_basis"].reshape(253, -1).T, dtype=np.float32
            )
            self.template_joints = np.ascontiguousarray(d["template_joint_positions"], dtype=np.float32)  # (4, 3)
            self.joint_id_basis = np.ascontiguousarray(d["joint_identity_basis"], dtype=np.float32)  # (253, 4, 3)
            self.skin_weights = np.ascontiguousarray(d["skinning_weights"], dtype=np.float32)  # (4, V)
            # Precompute active vertex masks per joint once
            self.skin_active = [self.skin_weights[k] > 1e-5 for k in range(4)]

            self.colors = _build_vertex_colors(d["vertex_groups"], group_names)
        self.uvs = np.zeros((self.num_verts, 2), dtype=np.float32)

        # Framing center (slightly above head joint so face+neck sit nicely centered)
        self.target_y = 0.255
        self.default_distance = 0.72


class GnmHeadMeshDriver:
    """Real-time driver for `GnmHeadMeshModel` using 383 PCA expr + 253 identity + LBS."""

    def __init__(
        self,
        model: GnmHeadMeshModel,
        mirror: bool = True,
        smoothing: float = 0.25,
        expression_gain: float = 1.0,
        use_identity: bool = True,
    ) -> None:
        self.model = model
        self.mirror = bool(mirror)
        self.expression_gain = max(0.5, min(2.5, float(expression_gain)))
        self.use_identity = bool(use_identity)
        self._smoothing_lerp = max(0.18, min(0.95, 1.0 - float(smoothing) * 0.72))

        self.target_expr = np.zeros(383, dtype=np.float32)
        self.current_expr = np.zeros(383, dtype=np.float32)
        self.target_id = np.zeros(253, dtype=np.float32)
        self.current_id = np.zeros(253, dtype=np.float32)

        self.target_head_q = quat_identity()
        self.current_head_q = quat_identity()
        self.target_left_eye_q = quat_identity()
        self.current_left_eye_q = quat_identity()
        self.target_right_eye_q = quat_identity()
        self.current_right_eye_q = quat_identity()

        self.cur_positions = self.model.template_verts.copy()
        self.cur_normals = np.zeros((self.model.num_verts, 3), dtype=np.float32)
        self.dirty = True
        self._id_dirty = True
        self._cached_base_verts = self.model.template_verts.copy()
        self._cached_base_joints = self.model.template_joints.copy()
        self._recompute_mesh()

    @property
    def indices_flat(self) -> np.ndarray:
        return self.model.triangles_mirrored_flat if self.mirror else self.model.triangles_flat

    def set_mirror(self, mirror: bool) -> None:
        m = bool(mirror)
        if m != self.mirror:
            self.mirror = m
            self._recompute_mesh()

    def set_smoothing(self, alpha: float) -> None:
        self._smoothing_lerp = max(0.18, min(0.95, 1.0 - float(alpha) * 0.72))

    def set_expression_gain(self, gain: float) -> None:
        self.expression_gain = max(0.5, min(2.5, float(gain)))

    def set_use_identity(self, enabled: bool) -> None:
        val = bool(enabled)
        if val != self.use_identity:
            self.use_identity = val
            self._id_dirty = True
            self._recompute_mesh()

    def reset_pose(self) -> None:
        self.target_expr.fill(0.0)
        self.current_expr.fill(0.0)
        self.target_id.fill(0.0)
        self.current_id.fill(0.0)
        self.target_head_q = quat_identity()
        self.current_head_q = quat_identity()
        self.target_left_eye_q = quat_identity()
        self.current_left_eye_q = quat_identity()
        self.target_right_eye_q = quat_identity()
        self.current_right_eye_q = quat_identity()
        self._id_dirty = True
        self._recompute_mesh()

    def apply_frame(
        self,
        expression_383: np.ndarray,
        identity_253: np.ndarray | None,
        head_rotvec: np.ndarray,
        left_eye_rotvec: np.ndarray,
        right_eye_rotvec: np.ndarray,
        immediate: bool = False,
    ) -> None:
        ex = np.asarray(expression_383, dtype=np.float32).reshape(-1)
        ex = np.clip(np.nan_to_num(ex, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)
        if abs(self.expression_gain - 1.0) > 1e-3:
            ex = ex * self.expression_gain
        self.target_expr[:] = ex

        if identity_253 is not None and identity_253.size == 253:
            idc = np.asarray(identity_253, dtype=np.float32).reshape(-1)
            idc = np.nan_to_num(idc, nan=0.0, posinf=5.0, neginf=-5.0)
            # Guard extreme out-of-distribution eye/head coefficients
            idc[:170] = np.clip(idc[:170], -5.0, 5.0)
            idc[170:173] = np.clip(idc[170:173], -4.0, 4.0)
            idc[173:] = np.clip(idc[173:], -5.0, 5.0)
            self.target_id[:] = idc
        else:
            self.target_id.fill(0.0)

        self.target_head_q = rotvec_to_quat(float(head_rotvec[0]), float(head_rotvec[1]), float(head_rotvec[2]))
        self.target_left_eye_q = rotvec_to_quat(
            float(left_eye_rotvec[0]), float(left_eye_rotvec[1]), 0.0
        )
        self.target_right_eye_q = rotvec_to_quat(
            float(right_eye_rotvec[0]), float(right_eye_rotvec[1]), 0.0
        )

        if immediate:
            self.current_expr[:] = self.target_expr
            self.current_id[:] = self.target_id
            self.current_head_q = self.target_head_q.copy()
            self.current_left_eye_q = self.target_left_eye_q.copy()
            self.current_right_eye_q = self.target_right_eye_q.copy()
            self._id_dirty = True
            self._recompute_mesh()

    def update(self, dt_sec: float) -> None:
        dt = min(0.06, max(0.001, float(dt_sec)))
        t = 1.0 - math.pow(1.0 - self._smoothing_lerp, dt * 30.0)
        t_eye = min(1.0, 1.0 - math.pow(1.0 - min(0.95, self._smoothing_lerp * 1.25), dt * 30.0))
        t_id = min(1.0, t * 0.25)

        self.current_expr += (self.target_expr - self.current_expr) * t
        if self.use_identity:
            diff = float(np.max(np.abs(self.target_id - self.current_id)))
            if diff > 1e-4:
                self.current_id += (self.target_id - self.current_id) * t_id
                self._id_dirty = True

        self.current_head_q = quat_slerp(self.current_head_q, self.target_head_q, t)
        self.current_left_eye_q = quat_slerp(self.current_left_eye_q, self.target_left_eye_q, t_eye)
        self.current_right_eye_q = quat_slerp(self.current_right_eye_q, self.target_right_eye_q, t_eye)
        self._recompute_mesh()

    def _recompute_mesh(self) -> None:
        m = self.model
        if self._id_dirty:
            if self.use_identity and float(np.max(np.abs(self.current_id))) > 1e-5:
                dv_id = (m.id_basis_t @ self.current_id).reshape(m.num_verts, 3)
                self._cached_base_verts = m.template_verts + dv_id
                dj_id = np.tensordot(self.current_id, m.joint_id_basis, axes=(0, 0))
                self._cached_base_joints = m.template_joints + dj_id
            else:
                self._cached_base_verts = m.template_verts
                self._cached_base_joints = m.template_joints
            self._id_dirty = False

        # 1. Additive 383-dim PCA expression displacement
        dv_ex = (m.expr_basis_t @ self.current_expr).reshape(m.num_verts, 3)
        v_local = self._cached_base_verts + dv_ex

        # 2. Forward kinematics for 4 joints: neck(0) -> head(1) -> left_eye(2), right_eye(3)
        j = self._cached_base_joints
        head_rv = quat_to_rotvec(self.current_head_q)
        r_neck = quat_to_mat3(rotvec_to_quat(*(head_rv * 0.25)))
        r_head_local = quat_to_mat3(rotvec_to_quat(*(head_rv * 0.75)))
        r_le_local = quat_to_mat3(self.current_left_eye_q)
        r_re_local = quat_to_mat3(self.current_right_eye_q)

        # Global rotations & joint positions
        rg0 = r_neck
        pg0 = j[0]

        rg1 = rg0 @ r_head_local
        pg1 = pg0 + rg0 @ (j[1] - j[0])

        rg2 = rg1 @ r_le_local
        pg2 = pg1 + rg1 @ (j[2] - j[1])

        rg3 = rg1 @ r_re_local
        pg3 = pg1 + rg1 @ (j[3] - j[1])

        rots = (rg0, rg1, rg2, rg3)
        trans = (
            pg0 - rg0 @ j[0],
            pg1 - rg1 @ j[1],
            pg2 - rg2 @ j[2],
            pg3 - rg3 @ j[3],
        )

        # 3. Linear Blend Skinning across 4 joints
        v_out = np.zeros_like(v_local)
        for k in range(4):
            active = m.skin_active[k]
            va = v_local[active] @ rots[k].T + trans[k]
            v_out[active] += va * m.skin_weights[k][active, None]

        # 4. Exact mirror reflection in screen space (zero approximation across all 383 PCA dims)
        if self.mirror:
            v_out[:, 0] = -v_out[:, 0]

        # 5. Fast vectorized smooth vertex normals via bincount (~2x faster than np.add.at)
        tris = m.triangles[:, [0, 2, 1]] if self.mirror else m.triangles
        t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
        fn = np.cross(v_out[t1] - v_out[t0], v_out[t2] - v_out[t0])

        nv = m.num_verts
        nrm = np.empty_like(v_out)
        for c in range(3):
            fc = fn[:, c]
            nrm[:, c] = (
                np.bincount(t0, fc, nv)
                + np.bincount(t1, fc, nv)
                + np.bincount(t2, fc, nv)
            )
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm /= np.maximum(lens, 1e-8)

        self.cur_positions = np.ascontiguousarray(v_out, dtype=np.float32)
        self.cur_normals = np.ascontiguousarray(nrm, dtype=np.float32)
        self.dirty = True
