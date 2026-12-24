"""Fast 3D rotation, quaternion, matrix, and One-Euro filter utilities."""

from __future__ import annotations

import math
import numpy as np


def rotvec_to_mat3(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rodrigues formula: axis-angle vector (rad) -> row-major 3x3 float32 matrix."""
    theta2 = rx * rx + ry * ry + rz * rz
    if theta2 < 1e-12:
        return np.array(
            [
                [1.0, -rz, ry],
                [rz, 1.0, -rx],
                [-ry, rx, 1.0],
            ],
            dtype=np.float32,
        )
    theta = math.sqrt(theta2)
    inv = 1.0 / theta
    kx, ky, kz = rx * inv, ry * inv, rz * inv
    c = math.cos(theta)
    s = math.sin(theta)
    omc = 1.0 - c
    return np.array(
        [
            [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
            [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
            [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
        ],
        dtype=np.float32,
    )


def orthonormalize_mat3(m: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalization of a 3x3 rotation matrix."""
    m = np.asarray(m, dtype=np.float32)
    x = m[:, 0]
    x = x / (float(np.linalg.norm(x)) or 1.0)
    y = m[:, 1] - float(np.dot(x, m[:, 1])) * x
    y = y / (float(np.linalg.norm(y)) or 1.0)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def mat3_to_rotvec(m: np.ndarray) -> np.ndarray:
    """Extract axis-angle rotation vector [rx, ry, rz] (rad) from 3x3 matrix."""
    m = np.asarray(m, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-6:
        return np.array(
            [
                0.5 * (m[2, 1] - m[1, 2]),
                0.5 * (m[0, 2] - m[2, 0]),
                0.5 * (m[1, 0] - m[0, 1]),
            ],
            dtype=np.float32,
        )
    sin_t = math.sin(theta)
    if abs(sin_t) > 1e-5:
        scale = theta / (2.0 * sin_t)
        return np.array(
            [
                (m[2, 1] - m[1, 2]) * scale,
                (m[0, 2] - m[2, 0]) * scale,
                (m[1, 0] - m[0, 1]) * scale,
            ],
            dtype=np.float32,
        )
    # Near pi fallback: pick largest diagonal component for stable sign extraction
    diag = [m[0, 0], m[1, 1], m[2, 2]]
    k = int(np.argmax(diag))
    axis = np.zeros(3, dtype=np.float64)
    axis[k] = math.sqrt(max(0.0, 0.5 * (diag[k] + 1.0)))
    if axis[k] > 1e-8:
        for i in range(3):
            if i != k:
                axis[i] = 0.5 * (m[k, i] + m[i, k]) / (2.0 * axis[k])
    norm = float(np.linalg.norm(axis)) or 1.0
    return (axis / norm * theta).astype(np.float32)


def rotvec_to_extrinsic_xyz(rx: float, ry: float, rz: float) -> tuple[float, float, float]:
    """Extrinsic XYZ Euler angles [ex, ey, ez] (rad) matching scipy 'xyz'."""
    m = rotvec_to_mat3(rx, ry, rz)
    sy = -max(-1.0, min(1.0, float(m[2, 0])))
    ey = math.asin(sy)
    cy = math.cos(ey)
    if abs(cy) > 1e-6:
        ex = math.atan2(float(m[2, 1]), float(m[2, 2]))
        ez = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:
        ex = math.atan2(-float(m[1, 2]), float(m[1, 1]))
        ez = 0.0
    return ex, ey, ez


# Quaternions stored as [x, y, z, w] float32 (matching glTF 2.0 convention)


def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return quat_identity()
    return (q / n).astype(np.float32)


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    half = 0.5 * angle
    s = math.sin(half)
    c = math.cos(half)
    ax = np.asarray(axis, dtype=np.float32)
    n = float(np.linalg.norm(ax))
    if n < 1e-8:
        return quat_identity()
    ax = ax / n
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float32)


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] -> 3x3 float32 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] -> shortest-arc axis-angle vector (rad)."""
    q = np.asarray(q, dtype=np.float32)
    w = float(q[3])
    v = q[:3]
    if w < 0.0:
        w = -w
        v = -v
    vn = float(np.linalg.norm(v))
    if vn < 1e-7:
        return np.zeros(3, dtype=np.float32)
    ang = 2.0 * math.atan2(vn, max(-1.0, min(1.0, w)))
    return (v / vn) * ang


def rotvec_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < 1e-6:
        return quat_identity()
    half = 0.5 * angle
    s = math.sin(half) / angle
    return np.array([rx * s, ry * s, rz * s, math.cos(half)], dtype=np.float32)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float32,
    )


def quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    dot = float(np.dot(a, b))
    b2 = b
    if dot < 0.0:
        b2 = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(a + t * (b2 - a))
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    sin0 = math.sin(theta0)
    theta = theta0 * t
    s0 = math.sin(theta0 - theta) / sin0
    s1 = math.sin(theta) / sin0
    return (s0 * a + s1 * b2).astype(np.float32)


def mat4_trs(translation: np.ndarray, quat_xyzw: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Build column-vector (row-major numpy) 4x4 TRS matrix."""
    x, y, z, w = float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])
    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [(1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy, (2.0 * (xz + wy)) * sz, float(translation[0])],
            [(2.0 * (xy + wz)) * sx, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz, float(translation[1])],
            [(2.0 * (xz - wy)) * sx, (2.0 * (yz + wx)) * sy, (1.0 - 2.0 * (xx + yy)) * sz, float(translation[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def mat4_perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Standard OpenGL right-handed perspective projection matrix (row-major)."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    nf = 1.0 / (near - far)
    return np.array(
        [
            [f / max(aspect, 1e-4), 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) * nf, 2.0 * far * near * nf],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Standard OpenGL look-at view matrix (row-major)."""
    f = target - eye
    f = f / (float(np.linalg.norm(f)) or 1.0)
    s = np.cross(f, up)
    s = s / (float(np.linalg.norm(s)) or 1.0)
    u = np.cross(s, f)
    return np.array(
        [
            [s[0], s[1], s[2], -float(np.dot(s, eye))],
            [u[0], u[1], u[2], -float(np.dot(u, eye))],
            [-f[0], -f[1], -f[2], float(np.dot(f, eye))],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


class OneEuroVec3:
    """Speed-adaptive One-Euro filter for 3D rotation vectors (radians)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 2.8, d_cutoff: float = 1.0, deadband: float = 0.002):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.deadband = deadband
        self._x_prev: np.ndarray | None = None
        self._dx_prev = np.zeros(3, dtype=np.float32)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev.fill(0.0)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self._x_prev is None or dt <= 0.0:
            self._x_prev = x.copy()
            self._dx_prev.fill(0.0)
            return x.copy()

        diff = x - self._x_prev
        if float(np.linalg.norm(diff)) < self.deadband:
            return self._x_prev.copy()

        dt_c = max(0.001, min(0.2, float(dt)))
        dx = diff / dt_c
        a_d = self._alpha(self.d_cutoff, dt_c)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt_c)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat.astype(np.float32)
        self._dx_prev = dx_hat.astype(np.float32)
        return self._x_prev.copy()
