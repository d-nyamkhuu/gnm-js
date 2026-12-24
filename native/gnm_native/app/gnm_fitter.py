"""
Fast vectorized NumPy port of `src/gnm/gnmLandmarkModel.ts` + `src/gnm/gnmFitter.ts`.

Fits 729 dense 2D facial + tongue + iris landmarks (and per-point image sigmas)
from `glr_head_large` (or `glr_head_small`) against the compact 876 KB GNM-729
basis (`public/data/gnm_v4_landmarks.bin` + `.json`) in ~1 ms/frame.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .math3d import OneEuroVec3, mat3_to_rotvec, orthonormalize_mat3, rotvec_to_mat3

# Frames used to calibrate the face shape before it is locked. The constants of the new-person
# check are shared with `src/gnm/gnmFitter.ts`; keep both in step.
_IDENTITY_FRAMES = 45
_IDENTITY_BASELINE_FRAMES = 30
_IDENTITY_MISMATCH_RATIO = 1.6
# cos(20 deg): turned further, the calibrated face fits up to 1.7x worse as well.
_IDENTITY_CHECK_MIN_FACING = 0.94
_MISMATCH_FRAMES = 45
_MISMATCH_FRAMES_REACQUIRED = 12

_MAX_EYE_UP_RAD = math.radians(16.0)
_MAX_EYE_DOWN_RAD = math.radians(26.0)
_MAX_EYE_YAW_RAD = math.radians(30.0)


@dataclass
class GnmFitResult:
    pca_expression_383: np.ndarray
    head_rotvec: np.ndarray
    left_eye_rotvec: np.ndarray
    right_eye_rotvec: np.ndarray
    translation: np.ndarray
    reprojection_error_px: float
    fit_ms: float


@dataclass
class _RegionBlock:
    name: str
    start: int
    count: int
    active_lm: np.ndarray  # int32 [M]
    basis_slice: np.ndarray  # float32 [M, 3, count] for fast vectorized matmul


class GnmLandmarkModel:
    def __init__(self, data_dir: Path) -> None:
        meta_path = data_dir / "gnm_v4_landmarks.json"
        bin_path = data_dir / "gnm_v4_landmarks.bin"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = bin_path.read_bytes()

        def decode(name: str) -> np.ndarray:
            spec = meta["sections"][name]
            dt = np.float32 if spec["dtype"] == "float32" else np.float16
            arr = np.frombuffer(
                raw, dtype=dt, count=spec["byteLength"] // np.dtype(dt).itemsize, offset=spec["byteOffset"]
            )
            return arr.astype(np.float32, copy=True).reshape(spec["shape"])

        self.meta = meta
        self.num_landmarks = int(meta["numLandmarks"])
        self.num_joints = int(meta["numJoints"])
        self.full_expression_dim = int(meta["fullExpressionDim"])
        self.identity_indices = np.array(meta["identityIndices"], dtype=np.int32)
        self.expression_indices = np.array(meta["expressionIndices"], dtype=np.int32)
        self.k_identity = len(self.identity_indices)
        self.k_expression = len(self.expression_indices)

        self.template_vertices = decode("templateVertices")  # [729, 3]
        self.template_joints = decode("templateJoints")  # [4, 3]
        self.skinning_weights = decode("skinningWeights")  # [4, 729]
        self.joint_identity_basis = decode("jointIdentityBasis")  # [48, 4, 3]
        self.identity_basis = decode("identityBasis")  # [48, 729, 3]
        self.expression_basis = decode("expressionBasis")  # [152, 729, 3]

        lg = meta["landmarkGroups"]
        self.left_eye = np.array(lg["leftEye"], dtype=np.int32)
        self.right_eye = np.array(lg["rightEye"], dtype=np.int32)
        self.left_eye_socket = np.array(lg["leftEyeSocket"], dtype=np.int32)
        self.right_eye_socket = np.array(lg["rightEyeSocket"], dtype=np.int32)
        self.tongue = np.array(lg["tongue"], dtype=np.int32)
        self.rigid_anchors = np.array(lg["rigidAnchors"], dtype=np.int32)
        self.connectivity = np.array(meta["connectivity"], dtype=np.int32).reshape(-1, 2)

        excluded = set(lg["leftEye"]) | set(lg["rightEye"]) | set(lg["tongue"])
        self.face_landmarks = np.array(
            [li for li in range(self.num_landmarks) if li not in excluded and self.skinning_weights[1, li] > 0.5],
            dtype=np.int32,
        )

        # Precompute reshaped [729, 3, K] views for vectorized Jacobians
        self.identity_basis_face = np.ascontiguousarray(
            self.identity_basis[:, self.face_landmarks, :].transpose(1, 2, 0)
        )  # [F, 3, 48]

        self.region_blocks: list[_RegionBlock] = []
        for name, (start, end) in meta["expressionRegionRanges"].items():
            sub = self.expression_basis[start:end]  # [dim, 729, 3]
            energy = np.sum(sub * sub, axis=(0, 2))
            active_lm = np.flatnonzero(energy > 1e-8).astype(np.int32)
            # [M, 3, dim]
            b_slice = np.ascontiguousarray(sub[:, active_lm, :].transpose(1, 2, 0))
            self.region_blocks.append(
                _RegionBlock(name=name, start=int(start), count=int(end - start), active_lm=active_lm, basis_slice=b_slice)
            )


class GnmLandmarkFitter:
    def __init__(self, model: GnmLandmarkModel) -> None:
        self.model = model
        self._initialized = False
        self._head_rot = np.eye(3, dtype=np.float32)
        self._translation = np.array([0.0, 0.0, 0.65], dtype=np.float32)
        self._identity = np.zeros(model.k_identity, dtype=np.float32)
        self._active_exp = np.zeros(model.k_expression, dtype=np.float32)
        self._prev_active_exp = np.zeros(model.k_expression, dtype=np.float32)
        self._left_eye = np.zeros(3, dtype=np.float32)
        self._right_eye = np.zeros(3, dtype=np.float32)

        self._neutral_head_inv: np.ndarray | None = None
        self._neutral_left_eye = np.zeros(3, dtype=np.float32)
        self._neutral_right_eye = np.zeros(3, dtype=np.float32)
        self._eye_baseline_frames = 0
        self._eye_baseline_accum_l = np.zeros(2, dtype=np.float32)
        self._eye_baseline_accum_r = np.zeros(2, dtype=np.float32)
        self._identity_frames = 0
        # Detects a different face after the identity is locked (see `_check_identity`)
        self._identity_fit_error = 0.0
        self._identity_fit_frames = 0
        self._identity_mismatch_frames = 0
        self._face_reacquired = False
        self._new_face_pending = False

        self._head_filter = OneEuroVec3(min_cutoff=1.4, beta=3.2, deadband=0.0025)
        self._last_ts: float | None = None
        self._last_was_static = False
        self._has_pose = False

        self._neutral_verts = model.template_vertices.copy()
        self._shaped_verts = model.template_vertices.copy()
        self._joints = model.template_joints.copy()
        self._lm_weights = np.zeros(model.num_landmarks, dtype=np.float32)

    def reset(self, keep_neutral: bool = False) -> None:
        """
        Forget the tracked face (pose, identity, expression, filters).

        A neutral pose set with `calibrate_neutral()` is cleared too unless `keep_neutral` is
        set. The automatic gaze baseline always starts over.
        """
        self.forget_face()
        if not keep_neutral or self._neutral_head_inv is None:
            self.clear_neutral()

    def notify_tracking_lost(self) -> None:
        """
        The face left the view: keep its shape, but check quickly whether the next one fits it.

        Port of `notifyTrackingLost()`. `forget_face()` is the stricter alternative.
        """
        self._initialized = False
        self._head_filter.reset()
        self._active_exp.fill(0.0)
        self._shaped_verts[:] = self._neutral_verts
        self._identity_mismatch_frames = 0
        self._face_reacquired = True

    def _check_identity(self, relative_error: float) -> bool:
        """
        True once the locked face shape has fitted much worse than it did after calibration for
        long enough to rule out a passing expression or motion blur, i.e. for a different person.

        Only frontal frames are judged.
        """
        if self._head_rot[2, 2] < _IDENTITY_CHECK_MIN_FACING:
            return False
        if self._identity_fit_frames < _IDENTITY_BASELINE_FRAMES:
            self._identity_fit_frames += 1
            self._identity_fit_error += (relative_error - self._identity_fit_error) / self._identity_fit_frames
            return False
        if relative_error <= self._identity_fit_error * _IDENTITY_MISMATCH_RATIO:
            self._identity_mismatch_frames = 0
            self._face_reacquired = False
            return False
        self._identity_mismatch_frames += 1
        needed = _MISMATCH_FRAMES_REACQUIRED if self._face_reacquired else _MISMATCH_FRAMES
        return self._identity_mismatch_frames >= needed

    def forget_face(self) -> None:
        """Drop pose, face shape, expression and filters. Neutral pose and gaze baseline stay."""
        self._initialized = False
        self._has_pose = False
        self._last_was_static = False
        self._last_ts = None
        self._head_filter.reset()
        self._head_rot = np.eye(3, dtype=np.float32)
        self._translation = np.array([0.0, 0.0, 0.65], dtype=np.float32)
        self._identity.fill(0.0)
        self._active_exp.fill(0.0)
        self._prev_active_exp.fill(0.0)
        self._left_eye.fill(0.0)
        self._right_eye.fill(0.0)
        self._identity_frames = 0
        self._identity_fit_error = 0.0
        self._identity_fit_frames = 0
        self._identity_mismatch_frames = 0
        self._face_reacquired = False
        self._new_face_pending = False
        self._rebuild_identity()
        self._shaped_verts[:] = self._neutral_verts

    def calibrate_neutral(self) -> bool:
        """Use the last fitted pose as neutral. Returns False when no face was fitted yet."""
        if not self._has_pose:
            return False
        self._neutral_head_inv = self._head_rot.T.copy()
        self._neutral_left_eye = self._left_eye.copy()
        self._neutral_right_eye = self._right_eye.copy()
        self._eye_baseline_frames = 6
        self._head_filter.reset()
        return True

    def export_neutral(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The deliberately calibrated neutral pose, or None if there is none."""
        if self._neutral_head_inv is None:
            return None
        return self._neutral_head_inv.copy(), self._neutral_left_eye.copy(), self._neutral_right_eye.copy()

    def import_neutral(self, neutral: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self._neutral_head_inv, self._neutral_left_eye, self._neutral_right_eye = (a.copy() for a in neutral)
        self._eye_baseline_frames = 6

    def clear_neutral(self) -> None:
        self._neutral_head_inv = None
        self._neutral_left_eye.fill(0.0)
        self._neutral_right_eye.fill(0.0)
        self._eye_baseline_frames = 0
        self._eye_baseline_accum_l.fill(0.0)
        self._eye_baseline_accum_r.fill(0.0)
        self._head_filter.reset()

    def fit(
        self,
        landmarks_2d: np.ndarray,  # [729, 2] float32 pixels of an img_w x img_h image
        image_sigmas: np.ndarray,  # [729] float32, same pixel units
        img_w: float,
        img_h: float,
        calibrate_identity: bool = True,
        temporal_smoothness: float = 0.25,
        static_refine: bool = False,
    ) -> GnmFitResult:
        t0 = time.perf_counter()
        if self._new_face_pending:
            self.reset(keep_neutral=True)
        # A still never inherits from, or leaks into, the frames around it.
        if static_refine or self._last_was_static:
            self.forget_face()
        self._last_was_static = static_refine

        lm = np.asarray(landmarks_2d, dtype=np.float32).reshape(-1, 2)
        sig = np.asarray(image_sigmas, dtype=np.float32).reshape(-1)
        f = 1.15 * float(max(img_w, img_h))
        cx = 0.5 * float(img_w)
        cy = 0.5 * float(img_h)

        face_scale = self._compute_weights(lm, sig, img_w, img_h)
        if not self._initialized:
            self._init_pose(lm, f, cx, cy, face_scale)
            self._initialized = True

        warm = (not static_refine) and self._identity_frames > 3
        outer = 2 if static_refine else 1
        temp_w = 0.0 if static_refine else (0.2 + temporal_smoothness * 3.5)
        self._prev_active_exp[:] = self._active_exp

        for p in range(outer):
            rigid_iters = 2 if warm else (6 if p == 0 else 3)
            self._solve_rigid_pose(lm, f, cx, cy, self.model.rigid_anchors, rigid_iters)
            if not warm and (p > 0 or self._identity_frames > 0):
                self._solve_rigid_pose(lm, f, cx, cy, self.model.face_landmarks, 2)

            if calibrate_identity and (static_refine or self._identity_frames < _IDENTITY_FRAMES):
                lr = 0.35 if static_refine else (0.25 if self._identity_frames < 10 else 0.08)
                self._update_identity(lm, f, cx, cy, lr)
                self._identity_frames += 1
                self._rebuild_identity()
                self._rebuild_shaped()

            self._solve_regional_expressions(lm, f, cx, cy, temp_w, 1 if warm else 2)
            self._rebuild_shaped()
            self._solve_rigid_pose(lm, f, cx, cy, self.model.face_landmarks, 2 if warm else 1)

        # Eye gaze with socket compensation + 80/20 binocular coupling
        sm_eye = 0.0 if static_refine else temporal_smoothness
        self._solve_eye_gaze(lm, f, cx, cy, self.model.left_eye, self.model.left_eye_socket, 2, self._left_eye, sm_eye)
        self._solve_eye_gaze(lm, f, cx, cy, self.model.right_eye, self.model.right_eye_socket, 3, self._right_eye, sm_eye)

        lx, ly = float(self._left_eye[0]), float(self._left_eye[1])
        rx, ry = float(self._right_eye[0]), float(self._right_eye[1])
        self._left_eye[:] = (0.8 * lx + 0.2 * rx, 0.8 * ly + 0.2 * ry, 0.0)
        self._right_eye[:] = (0.8 * rx + 0.2 * lx, 0.8 * ry + 0.2 * ly, 0.0)

        if not static_refine and self._neutral_head_inv is None and self._eye_baseline_frames < 6:
            self._eye_baseline_frames += 1
            self._eye_baseline_accum_l += self._left_eye[:2]
            self._eye_baseline_accum_r += self._right_eye[:2]
            inv = 1.0 / float(self._eye_baseline_frames)
            self._neutral_left_eye[:2] = self._eye_baseline_accum_l * inv
            self._neutral_right_eye[:2] = self._eye_baseline_accum_r * inv

        # Scatter 152 active regional PCA dims into full 383-dim vector
        pca383 = np.zeros(self.model.full_expression_dim, dtype=np.float32)
        pca383[self.model.expression_indices] = np.clip(self._active_exp, -4.5, 4.5)

        out_head = (self._head_rot @ self._neutral_head_inv) if self._neutral_head_inv is not None else self._head_rot
        raw_head_rv = mat3_to_rotvec(out_head)

        now = time.perf_counter()
        if static_refine or self._last_ts is None:
            head_rv = raw_head_rv
            self._head_filter.reset()
        else:
            head_rv = self._head_filter.filter(raw_head_rv, now - self._last_ts)
        self._last_ts = None if static_refine else now
        self._has_pose = True

        # Stills apply a deliberate neutral pose but never the automatic live-stream gaze baseline.
        use_eye_base = self._neutral_head_inv is not None or (not static_refine and self._eye_baseline_frames > 0)
        out_l = (self._left_eye - self._neutral_left_eye) if use_eye_base else self._left_eye.copy()
        out_r = (self._right_eye - self._neutral_right_eye) if use_eye_base else self._right_eye.copy()
        out_l[2] = 0.0
        out_r[2] = 0.0

        reproj = self._compute_reproj_error(lm, f, cx, cy)
        identity_locked = calibrate_identity and not static_refine and self._identity_frames >= _IDENTITY_FRAMES
        if identity_locked and self._check_identity(reproj / face_scale):
            self._new_face_pending = True  # applied by the next call, as in the web fitter
        return GnmFitResult(
            pca_expression_383=pca383,
            head_rotvec=head_rv,
            left_eye_rotvec=out_l,
            right_eye_rotvec=out_r,
            translation=self._translation.copy(),
            reprojection_error_px=reproj,
            fit_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _compute_weights(self, lm: np.ndarray, sig: np.ndarray, img_w: float, img_h: float) -> float:
        finite = np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 1]) & np.isfinite(sig)
        if not np.any(finite):
            self._lm_weights.fill(0.0)
            return 100.0
        span = np.maximum(lm[finite, 0].max() - lm[finite, 0].min(), lm[finite, 1].max() - lm[finite, 1].min())
        face_scale = float(max(40.0, span))
        sigma_floor = max(1.5, face_scale * 0.008)
        sf2 = sigma_floor * sigma_floor

        in_bounds = (
            finite
            & (lm[:, 0] >= -img_w * 0.15)
            & (lm[:, 0] <= img_w * 1.15)
            & (lm[:, 1] >= -img_h * 0.15)
            & (lm[:, 1] <= img_h * 1.15)
        )
        w = np.zeros(self.model.num_landmarks, dtype=np.float32)
        w[in_bounds] = np.minimum(1.0, sf2 / (sig[in_bounds] * sig[in_bounds] + sf2))

        # Downweight uncertain tongue landmarks (mouth closed)
        t_idx = self.model.tongue
        uncertain = (sig[t_idx] / face_scale) > 0.032
        w[t_idx[uncertain]] *= 0.05
        self._lm_weights[:] = w
        return face_scale

    def _init_pose(self, lm: np.ndarray, f: float, cx: float, cy: float, face_scale: float) -> None:
        anc = self.model.rigid_anchors
        valid = self._lm_weights[anc] > 0
        if not np.any(valid):
            return
        anc = anc[valid]
        hp = self._joints[1]
        mean_u = float(np.mean(lm[anc, 0]))
        mean_v = float(np.mean(lm[anc, 1]))
        mean_m = np.mean(self._neutral_verts[anc] - hp, axis=0)
        tz = max(0.25, min(3.0, (0.21 * f) / face_scale))
        z_eff = max(0.15, tz - float(mean_m[2]))
        tx = ((mean_u - cx) * z_eff) / f - float(mean_m[0])
        ty = -((mean_v - cy) * z_eff) / f - float(mean_m[1])
        self._head_rot = np.eye(3, dtype=np.float32)
        self._translation[:] = (tx, ty, tz)

    def _solve_rigid_pose(
        self, lm: np.ndarray, f: float, cx: float, cy: float, indices: np.ndarray, iterations: int
    ) -> None:
        hp = self._joints[1]
        w_all = self._lm_weights[indices]
        keep = w_all > 1e-4
        if int(np.sum(keep)) < 8:
            return
        idx = indices[keep]
        w_base = w_all[keep].astype(np.float64)
        obs = lm[idx].astype(np.float64)
        v_loc = (self._shaped_verts[idx] - hp).astype(np.float64)

        for _ in range(iterations):
            R = self._head_rot.astype(np.float64)
            t = self._translation.astype(np.float64)
            p = v_loc @ R.T
            xc = p[:, 0] + t[0]
            yc = p[:, 1] + t[1]
            zc = t[2] - p[:, 2]
            ok = zc >= 0.08
            if int(np.sum(ok)) < 8:
                return
            inv_z = 1.0 / zc[ok]
            f_inv_z = f * inv_z
            xc_o, yc_o = xc[ok], yc[ok]
            p_o = p[ok]
            ru = obs[ok, 0] - (cx + f_inv_z * xc_o)
            rv = obs[ok, 1] - (cy - f_inv_z * yc_o)
            err = np.hypot(ru, rv)
            wt = w_base[ok] * np.where(err > 12.0, 12.0 / err, 1.0)

            du_dz = -f_inv_z * xc_o * inv_z
            dv_dz = f_inv_z * yc_o * inv_z
            n = len(wt)
            zeros = np.zeros(n, dtype=np.float64)
            ju = np.stack([du_dz * -p_o[:, 1], f_inv_z * p_o[:, 2] + du_dz * p_o[:, 0], f_inv_z * -p_o[:, 1], f_inv_z, zeros, du_dz], axis=1)
            jv = np.stack([f_inv_z * p_o[:, 2] + dv_dz * -p_o[:, 1], dv_dz * p_o[:, 0], -f_inv_z * p_o[:, 0], zeros, -f_inv_z, dv_dz], axis=1)

            sw = wt[:, None]
            A = (ju * sw).T @ ju + (jv * sw).T @ jv
            b = (ju * sw).T @ ru + (jv * sw).T @ rv
            A[0, 0] += 12.0
            A[1, 1] += 12.0
            A[2, 2] += 12.0
            A[3, 3] += 4.0
            A[4, 4] += 4.0
            A[5, 5] += 4.0
            try:
                x = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                return

            dw_norm = float(np.linalg.norm(x[:3]))
            scale = (0.35 / dw_norm) if dw_norm > 0.35 else 1.0
            dR = rotvec_to_mat3(float(x[0] * scale), float(x[1] * scale), float(x[2] * scale))
            self._head_rot = orthonormalize_mat3(dR @ self._head_rot)
            self._translation[0] += float(np.clip(x[3], -0.15, 0.15))
            self._translation[1] += float(np.clip(x[4], -0.15, 0.15))
            self._translation[2] = float(np.clip(self._translation[2] + np.clip(x[5], -0.15, 0.15), 0.18, 3.5))
            if dw_norm < 1e-4 and float(np.linalg.norm(x[3:])) < 1e-4:
                break

    def _update_identity(self, lm: np.ndarray, f: float, cx: float, cy: float, lr: float) -> None:
        idx = self.model.face_landmarks
        w = self._lm_weights[idx]
        keep = w > 1e-4
        if int(np.sum(keep)) < 8:
            return
        R = self._head_rot.astype(np.float64)
        t = self._translation.astype(np.float64)
        v_loc = (self._shaped_verts[idx[keep]] - self._joints[1]).astype(np.float64)
        p = v_loc @ R.T
        xc = p[:, 0] + t[0]
        yc = p[:, 1] + t[1]
        zc = t[2] - p[:, 2]
        ok = zc >= 0.08
        if int(np.sum(ok)) < 8:
            return

        inv_z = 1.0 / zc[ok]
        f_inv_z = f * inv_z
        obs = lm[idx[keep]][ok].astype(np.float64)
        ru = obs[:, 0] - (cx + f_inv_z * xc[ok])
        rv = obs[:, 1] - (cy - f_inv_z * yc[ok])
        wt = w[keep][ok].astype(np.float64)

        du_dxc = f_inv_z
        du_dzc = -f_inv_z * xc[ok] * inv_z
        dv_dyc = -f_inv_z
        dv_dzc = f_inv_z * yc[ok] * inv_z
        gu = du_dxc[:, None] * R[0] - du_dzc[:, None] * R[2]  # [N, 3]
        gv = dv_dyc[:, None] * R[1] - dv_dzc[:, None] * R[2]  # [N, 3]

        basis = self.model.identity_basis_face[keep][ok].astype(np.float64)  # [N, 3, K]
        ju = np.einsum("nc,nck->nk", gu, basis)
        jv = np.einsum("nc,nck->nk", gv, basis)

        sw = wt[:, None]
        A = (ju * sw).T @ ju + (jv * sw).T @ jv
        b = (ju * sw).T @ ru + (jv * sw).T @ rv
        prior = 40.0
        k_id = self.model.k_identity
        A[np.arange(k_id), np.arange(k_id)] += prior
        b -= prior * self._identity.astype(np.float64)
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return
        self._identity = np.clip(self._identity + lr * x.astype(np.float32), -3.0, 3.0)

    def _solve_regional_expressions(
        self, lm: np.ndarray, f: float, cx: float, cy: float, temp_lambda: float, sweeps: int
    ) -> None:
        R = self._head_rot.astype(np.float64)
        t = self._translation.astype(np.float64)
        hp = self._joints[1].astype(np.float64)
        tongue_idx = self.model.tongue

        for sweep in range(sweeps):
            for block in self.model.region_blocks:
                active = block.active_lm
                w = self._lm_weights[active]
                keep = w > 1e-4
                if not np.any(keep):
                    continue
                act_k = active[keep]
                v_loc = self._shaped_verts[act_k].astype(np.float64) - hp
                p = v_loc @ R.T
                xc = p[:, 0] + t[0]
                yc = p[:, 1] + t[1]
                zc = t[2] - p[:, 2]
                ok = zc >= 0.08
                if not np.any(ok):
                    continue

                inv_z = 1.0 / zc[ok]
                f_inv_z = f * inv_z
                obs = lm[act_k][ok].astype(np.float64)
                ru = obs[:, 0] - (cx + f_inv_z * xc[ok])
                rv = obs[:, 1] - (cy - f_inv_z * yc[ok])
                err = np.hypot(ru, rv)
                wt = w[keep][ok].astype(np.float64) * np.where(err > 14.0, 14.0 / err, 1.0)

                du_dxc = f_inv_z
                du_dzc = -f_inv_z * xc[ok] * inv_z
                dv_dyc = -f_inv_z
                dv_dzc = f_inv_z * yc[ok] * inv_z
                gu = du_dxc[:, None] * R[0] - du_dzc[:, None] * R[2]
                gv = dv_dyc[:, None] * R[1] - dv_dzc[:, None] * R[2]

                b_slice = block.basis_slice[keep][ok].astype(np.float64)
                ju = np.einsum("nc,nck->nk", gu, b_slice)
                jv = np.einsum("nc,nck->nk", gv, b_slice)

                sw = wt[:, None]
                A = (ju * sw).T @ ju + (jv * sw).T @ jv
                b = (ju * sw).T @ ru + (jv * sw).T @ rv

                is_tongue = block.name == "tongue"
                prior_l = 4.5 if is_tongue else 2.2
                t_l = (temp_lambda * 1.5) if is_tongue else temp_lambda
                s, c = block.start, block.count
                cur = self._active_exp[s : s + c].astype(np.float64)
                prev = self._prev_active_exp[s : s + c].astype(np.float64)
                diag = np.arange(c)
                A[diag, diag] += prior_l + t_l
                b -= prior_l * cur + t_l * (cur - prev)

                try:
                    x = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    continue

                old_exp = self._active_exp[s : s + c].copy()
                new_exp = np.clip(old_exp + x.astype(np.float32), -4.5, 4.5)
                self._active_exp[s : s + c] = new_exp

                # Propagate lower-face jaw motion to tongue landmarks before solving tongue block
                if block.name == "lower_face_region":
                    delta = new_exp - old_exp
                    t_basis = self.model.expression_basis[s : s + c, tongue_idx, :]  # [c, T, 3]
                    self._shaped_verts[tongue_idx] += np.einsum("k,ktc->tc", delta, t_basis)

            if sweep + 1 < sweeps:
                self._rebuild_shaped()

    def _solve_eye_gaze(
        self,
        lm: np.ndarray,
        f: float,
        cx: float,
        cy: float,
        eye_idx: np.ndarray,
        socket_idx: np.ndarray,
        joint_idx: int,
        eye_rv: np.ndarray,
        smoothness: float,
    ) -> None:
        hp = self._joints[1].astype(np.float64)
        ej = self._joints[joint_idx].astype(np.float64)
        e_rel = ej - hp
        R = self._head_rot.astype(np.float64)
        t = self._translation.astype(np.float64)

        # Eye-socket alignment residual compensation
        socket_du = 0.0
        socket_dv = 0.0
        sw_all = self._lm_weights[socket_idx]
        s_keep = sw_all > 1e-4
        if np.any(s_keep):
            si = socket_idx[s_keep]
            p = (self._shaped_verts[si].astype(np.float64) - hp) @ R.T
            zc = t[2] - p[:, 2]
            ok = zc >= 0.08
            if np.any(ok):
                f_inv_z = f / zc[ok]
                w_ok = sw_all[s_keep][ok].astype(np.float64)
                ws = float(np.sum(w_ok))
                if ws > 0.0:
                    socket_du = float(np.sum(w_ok * (lm[si[ok], 0] - (cx + f_inv_z * (p[ok, 0] + t[0]))))) / ws
                    socket_dv = float(np.sum(w_ok * (lm[si[ok], 1] - (cy - f_inv_z * (p[ok, 1] + t[1]))))) / ws

        prev_rx, prev_ry = float(eye_rv[0]), float(eye_rv[1])
        rx, ry = prev_rx, prev_ry
        ew = self._lm_weights[eye_idx]
        e_keep = ew > 1e-4
        if int(np.sum(e_keep)) < 3:
            return
        ei = eye_idx[e_keep]
        wt = ew[e_keep].astype(np.float64)
        ox = self._shaped_verts[ei].astype(np.float64) - ej
        obs = lm[ei].astype(np.float64)

        for _ in range(4):
            E = rotvec_to_mat3(rx, ry, 0.0).astype(np.float64)
            q = ox @ E.T
            v_loc = e_rel + q
            p = v_loc @ R.T
            xc = p[:, 0] + t[0]
            yc = p[:, 1] + t[1]
            zc = t[2] - p[:, 2]
            ok = zc >= 0.08
            if int(np.sum(ok)) < 3:
                break
            inv_z = 1.0 / zc[ok]
            f_inv_z = f * inv_z
            ru = obs[ok, 0] - socket_du - (cx + f_inv_z * xc[ok])
            rv = obs[ok, 1] - socket_dv - (cy - f_inv_z * yc[ok])

            du_dxc = f_inv_z
            du_dzc = -f_inv_z * xc[ok] * inv_z
            dv_dyc = -f_inv_z
            dv_dzc = f_inv_z * yc[ok] * inv_z
            gu = du_dxc[:, None] * R[0] - du_dzc[:, None] * R[2]
            gv = dv_dyc[:, None] * R[1] - dv_dzc[:, None] * R[2]

            qo = q[ok]
            ju0 = gu[:, 1] * -qo[:, 2] + gu[:, 2] * qo[:, 1]
            ju1 = gu[:, 0] * qo[:, 2] + gu[:, 2] * -qo[:, 0]
            jv0 = gv[:, 1] * -qo[:, 2] + gv[:, 2] * qo[:, 1]
            jv1 = gv[:, 0] * qo[:, 2] + gv[:, 2] * -qo[:, 0]
            wo = wt[ok]

            a00 = 14.0 + smoothness * 16.0 + float(np.sum(wo * (ju0 * ju0 + jv0 * jv0)))
            a01 = float(np.sum(wo * (ju0 * ju1 + jv0 * jv1)))
            a11 = 10.0 + smoothness * 16.0 + float(np.sum(wo * (ju1 * ju1 + jv1 * jv1)))
            b0 = -(14.0 * rx + smoothness * 16.0 * (rx - prev_rx)) + float(np.sum(wo * (ju0 * ru + jv0 * rv)))
            b1 = -(10.0 * ry + smoothness * 16.0 * (ry - prev_ry)) + float(np.sum(wo * (ju1 * ru + jv1 * rv)))
            det = a00 * a11 - a01 * a01
            if abs(det) < 1e-10:
                break
            drx = (a11 * b0 - a01 * b1) / det
            dry = (-a01 * b0 + a00 * b1) / det
            rx = max(-_MAX_EYE_UP_RAD, min(_MAX_EYE_DOWN_RAD, rx + drx))
            ry = max(-_MAX_EYE_YAW_RAD, min(_MAX_EYE_YAW_RAD, ry + dry))
            if math.hypot(drx, dry) < 1e-4:
                break

        eye_rv[:] = (rx, ry, 0.0)

    def _rebuild_identity(self) -> None:
        self._neutral_verts[:] = self.model.template_vertices + np.tensordot(
            self._identity, self.model.identity_basis, axes=(0, 0)
        )
        self._joints[:] = self.model.template_joints + np.tensordot(
            self._identity, self.model.joint_identity_basis, axes=(0, 0)
        )

    def _rebuild_shaped(self) -> None:
        self._shaped_verts[:] = self._neutral_verts + np.tensordot(
            self._active_exp, self.model.expression_basis, axes=(0, 0)
        )

    def _compute_reproj_error(self, lm: np.ndarray, f: float, cx: float, cy: float) -> float:
        idx = self.model.face_landmarks
        keep = self._lm_weights[idx] > 1e-4
        if not np.any(keep):
            return 0.0
        fi = idx[keep]
        p = (self._shaped_verts[fi] - self._joints[1]) @ self._head_rot.T
        zc = self._translation[2] - p[:, 2]
        ok = zc >= 0.08
        if not np.any(ok):
            return 0.0
        u = cx + (f * (p[ok, 0] + self._translation[0])) / zc[ok]
        v = cy - (f * (p[ok, 1] + self._translation[1])) / zc[ok]
        return float(np.mean(np.hypot(lm[fi[ok], 0] - u, lm[fi[ok], 1] - v)))
