/**
 * Fast zero-allocation 3D rotation and linear algebra utilities for real-time
 * browser Gauss-Newton fitting.
 */

/** Converts IEEE-754 half-precision uint16 to float32. */
export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

/**
 * Rodrigues formula: axis-angle vector `(rx, ry, rz)` -> row-major 3x3 matrix `out`.
 */
export function rotVecToMat3(rx: number, ry: number, rz: number, out: Float32Array): void {
  const theta2 = rx * rx + ry * ry + rz * rz;
  if (theta2 < 1e-12) {
    // Small-angle first-order approximation
    out[0] = 1;
    out[1] = -rz;
    out[2] = ry;
    out[3] = rz;
    out[4] = 1;
    out[5] = -rx;
    out[6] = -ry;
    out[7] = rx;
    out[8] = 1;
    return;
  }
  const theta = Math.sqrt(theta2);
  const inv = 1 / theta;
  const kx = rx * inv;
  const ky = ry * inv;
  const kz = rz * inv;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const omc = 1 - c;

  out[0] = c + kx * kx * omc;
  out[1] = kx * ky * omc - kz * s;
  out[2] = kx * kz * omc + ky * s;
  out[3] = ky * kx * omc + kz * s;
  out[4] = c + ky * ky * omc;
  out[5] = ky * kz * omc - kx * s;
  out[6] = kz * kx * omc - ky * s;
  out[7] = kz * ky * omc + kx * s;
  out[8] = c + kz * kz * omc;
}

/** Row-major 3x3 matrix multiply: `out = A * B` (safe if `out` aliases nothing). */
export function mulMat3(a: Float32Array, b: Float32Array, out: Float32Array): void {
  const a0 = a[0], a1 = a[1], a2 = a[2];
  const a3 = a[3], a4 = a[4], a5 = a[5];
  const a6 = a[6], a7 = a[7], a8 = a[8];

  const b0 = b[0], b1 = b[1], b2 = b[2];
  const b3 = b[3], b4 = b[4], b5 = b[5];
  const b6 = b[6], b7 = b[7], b8 = b[8];

  out[0] = a0 * b0 + a1 * b3 + a2 * b6;
  out[1] = a0 * b1 + a1 * b4 + a2 * b7;
  out[2] = a0 * b2 + a1 * b5 + a2 * b8;
  out[3] = a3 * b0 + a4 * b3 + a5 * b6;
  out[4] = a3 * b1 + a4 * b4 + a5 * b7;
  out[5] = a3 * b2 + a4 * b5 + a5 * b8;
  out[6] = a6 * b0 + a7 * b3 + a8 * b6;
  out[7] = a6 * b1 + a7 * b4 + a8 * b7;
  out[8] = a6 * b2 + a7 * b5 + a8 * b8;
}

/** Row-major 3x3 transpose multiply: `out = A^T * B`. */
export function mulMat3TransposeA(a: Float32Array, b: Float32Array, out: Float32Array): void {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        a[0 * 3 + r] * b[0 * 3 + c] +
        a[1 * 3 + r] * b[1 * 3 + c] +
        a[2 * 3 + r] * b[2 * 3 + c];
    }
  }
}

/** Re-orthonormalizes a 3x3 rotation matrix via Gram-Schmidt. */
export function orthonormalizeMat3(m: Float32Array): void {
  let x0 = m[0], x1 = m[3], x2 = m[6];
  let n = Math.hypot(x0, x1, x2) || 1;
  x0 /= n; x1 /= n; x2 /= n;

  let y0 = m[1], y1 = m[4], y2 = m[7];
  const d = x0 * y0 + x1 * y1 + x2 * y2;
  y0 -= d * x0; y1 -= d * x1; y2 -= d * x2;
  n = Math.hypot(y0, y1, y2) || 1;
  y0 /= n; y1 /= n; y2 /= n;

  const z0 = x1 * y2 - x2 * y1;
  const z1 = x2 * y0 - x0 * y2;
  const z2 = x0 * y1 - x1 * y0;

  m[0] = x0; m[1] = y0; m[2] = z0;
  m[3] = x1; m[4] = y1; m[5] = z1;
  m[6] = x2; m[7] = y2; m[8] = z2;
}

/**
 * Extracts axis-angle rotation vector `[rx, ry, rz]` from a row-major 3x3
 * rotation matrix `R`.
 */
export function mat3ToRotVec(m: Float32Array, out: Float32Array): void {
  const trace = m[0] + m[4] + m[8];
  const cosTheta = Math.max(-1, Math.min(1, 0.5 * (trace - 1)));
  const theta = Math.acos(cosTheta);

  if (theta < 1e-6) {
    out[0] = 0.5 * (m[7] - m[5]);
    out[1] = 0.5 * (m[2] - m[6]);
    out[2] = 0.5 * (m[3] - m[1]);
    return;
  }

  const sinTheta = Math.sin(theta);
  if (Math.abs(sinTheta) > 1e-5) {
    const scale = theta / (2 * sinTheta);
    out[0] = (m[7] - m[5]) * scale;
    out[1] = (m[2] - m[6]) * scale;
    out[2] = (m[3] - m[1]) * scale;
    return;
  }

  // Near pi fallback
  const ax = Math.sqrt(Math.max(0, 0.5 * (m[0] + 1)));
  const ay = Math.sqrt(Math.max(0, 0.5 * (m[4] + 1))) * (m[1] >= 0 ? 1 : -1);
  const az = Math.sqrt(Math.max(0, 0.5 * (m[8] + 1))) * (m[2] >= 0 ? 1 : -1);
  const norm = Math.hypot(ax, ay, az) || 1;
  out[0] = (ax / norm) * theta;
  out[1] = (ay / norm) * theta;
  out[2] = (az / norm) * theta;
}

/**
 * Extracts extrinsic XYZ Euler angles `[ex, ey, ez]` in radians from an
 * axis-angle vector (matching `scipy.spatial.transform.Rotation.as_euler('xyz')`).
 */
export function rotVecToExtrinsicXYZ(rx: number, ry: number, rz: number): [number, number, number] {
  const m = new Float32Array(9);
  rotVecToMat3(rx, ry, rz, m);
  // Extrinsic XYZ == Intrinsic ZYX -> R = Rz * Ry * Rx:
  // m[6] = -sin(ey), m[7] = cos(ey)*sin(ex), m[8] = cos(ey)*cos(ex)
  // m[3] = cos(ey)*sin(ez), m[0] = cos(ey)*cos(ez)
  const sy = -Math.max(-1, Math.min(1, m[6]));
  const ey = Math.asin(sy);
  const cy = Math.cos(ey);
  let ex = 0;
  let ez = 0;
  if (Math.abs(cy) > 1e-6) {
    ex = Math.atan2(m[7], m[8]);
    ez = Math.atan2(m[3], m[0]);
  } else {
    ex = Math.atan2(-m[5], m[4]);
    ez = 0;
  }
  return [ex, ey, ez];
}

/**
 * Solves symmetric positive-definite system `A * x = b` of dimension `n`
 * in-place via Cholesky decomposition `A = L * L^T`.
 *
 * `A` is a flat row-major `Float64Array` of length `>= n * n` (lower triangle used).
 * `b` is length `>= n`; result is written into `x`.
 * Returns `true` if factorization succeeded.
 */
export function solveSpdCholesky(
  a: Float64Array,
  b: Float64Array,
  x: Float64Array,
  n: number
): boolean {
  // In-place Cholesky factorization into lower triangle of `a`
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    for (let j = 0; j <= i; j++) {
      const jOff = j * n;
      let sum = a[iOff + j];
      for (let k = 0; k < j; k++) {
        sum -= a[iOff + k] * a[jOff + k];
      }
      if (i === j) {
        if (sum <= 1e-12 || !Number.isFinite(sum)) {
          return false;
        }
        a[iOff + j] = Math.sqrt(sum);
      } else {
        a[iOff + j] = sum / a[jOff + j];
      }
    }
  }

  // Forward substitution: L * y = b
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    let sum = b[i];
    for (let k = 0; k < i; k++) {
      sum -= a[iOff + k] * x[k];
    }
    x[i] = sum / a[iOff + i];
  }

  // Back substitution: L^T * x = y
  for (let i = n - 1; i >= 0; i--) {
    let sum = x[i];
    for (let k = i + 1; k < n; k++) {
      sum -= a[k * n + i] * x[k];
    }
    x[i] = sum / a[i * n + i];
  }

  return true;
}
