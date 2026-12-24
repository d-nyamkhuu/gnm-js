"""
Pure-NumPy runner for Google's `gnm-expression-mapper-v4` (`gnm_head_pca_to_openxr/model.tflite`)
plus exact Python port of `src/gnm/openxrPostprocess.ts`.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .math3d import rotvec_to_extrinsic_xyz

GNM_PCA_EXPRESSION_DIM = 383
OPENXR_BLENDSHAPE_COUNT = 68
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

OPENXR_EXPRESSION_NAMES: tuple[str, ...] = (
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
)


class OpenXRIdx:
    EYES_CLOSED_L = 12
    EYES_CLOSED_R = 13
    EYES_LOOK_DOWN_L = 14
    EYES_LOOK_DOWN_R = 15
    EYES_LOOK_LEFT_L = 16
    EYES_LOOK_LEFT_R = 17
    EYES_LOOK_RIGHT_L = 18
    EYES_LOOK_RIGHT_R = 19
    EYES_LOOK_UP_L = 20
    EYES_LOOK_UP_R = 21
    JAW_DROP = 24
    LID_TIGHTENER_L = 28
    LID_TIGHTENER_R = 29
    LIP_FUNNELER_LB = 34
    LIP_FUNNELER_RT = 37
    LIP_PRESSOR_L = 38
    LIP_PRESSOR_R = 39
    LIPS_TOWARD = 50
    LOWER_LIP_DEPRESSOR_L = 51
    LOWER_LIP_DEPRESSOR_R = 52
    UPPER_LID_RAISER_L = 59
    UPPER_LID_RAISER_R = 60
    UPPER_LIP_RAISER_L = 61
    UPPER_LIP_RAISER_R = 62
    TONGUE_OUT = 63
    TONGUE_LEFT = 64
    TONGUE_RIGHT = 65
    TONGUE_UP = 66
    TONGUE_DOWN = 67


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


@dataclass
class _MapperWeights:
    w_in: np.ndarray  # [256, 250] folded W1 @ W0
    b_in: np.ndarray  # [256]
    ln0_g: np.ndarray
    ln0_b: np.ndarray

    w_b1_1: np.ndarray  # [64, 256]
    b_b1_1: np.ndarray
    ln1_g: np.ndarray
    ln1_b: np.ndarray
    w_b1_2: np.ndarray  # [20, 64]
    b_b1_2: np.ndarray

    w_b2_1: np.ndarray  # [128, 256]
    b_b2_1: np.ndarray
    ln2_g: np.ndarray
    ln2_b: np.ndarray
    w_b2_2: np.ndarray  # [64, 128]
    b_b2_2: np.ndarray
    ln3_g: np.ndarray
    ln3_b: np.ndarray
    w_b2_3: np.ndarray  # [43, 64]
    b_b2_3: np.ndarray

    perm63: np.ndarray  # int32 [63]
    scale63: np.ndarray  # float32 [63]
    eps: float

    w_t1: np.ndarray  # [128, 12]
    b_t1: np.ndarray
    w_t2: np.ndarray  # [128, 128]
    b_t2: np.ndarray
    w_t3: np.ndarray  # [64, 128]
    b_t3: np.ndarray
    w_t4: np.ndarray  # [5, 64]
    b_t4: np.ndarray


def _parse_mapper_tflite(raw: bytes) -> _MapperWeights:
    def u16(o: int) -> int:
        return struct.unpack_from("<H", raw, o)[0]

    def i32(o: int) -> int:
        return struct.unpack_from("<i", raw, o)[0]

    def u32(o: int) -> int:
        return struct.unpack_from("<I", raw, o)[0]

    def foff(t: int, idx: int) -> int:
        vt = t - i32(t)
        vl = u16(vt)
        f = 4 + idx * 2
        if f >= vl:
            return 0
        r = u16(vt + f)
        return t + r if r else 0

    def tvec(t: int, idx: int) -> list[int]:
        p = foff(t, idx)
        if not p:
            return []
        v = p + u32(p)
        n = u32(v)
        return [v + 4 + i * 4 + u32(v + 4 + i * 4) for i in range(n)]

    root = u32(0)
    buffers = tvec(root, 4)
    sg = tvec(root, 2)[0]
    tensors = tvec(sg, 0)

    def read_arr(ti: int, dtype: np.dtype) -> np.ndarray:
        t = tensors[ti]
        pb = foff(t, 2)
        bi = u32(pb) if pb else 0
        b = buffers[bi]
        pd = foff(b, 0)
        if not pd:
            raise ValueError(f"Missing buffer for mapper tensor {ti}")
        v = pd + u32(pd)
        n_bytes = u32(v)
        return np.frombuffer(raw[v + 4 : v + 4 + n_bytes], dtype=dtype).copy()

    w0 = read_arr(13, np.float32).reshape(1149, 250)
    w1 = read_arr(12, np.float32).reshape(256, 1149)
    w_in = (w1 @ w0).astype(np.float32)  # exact folded trunk

    eps_arr = read_arr(33, np.float32)
    return _MapperWeights(
        w_in=w_in,
        b_in=read_arr(6, np.float32),
        ln0_g=read_arr(32, np.float32),
        ln0_b=read_arr(31, np.float32),
        w_b1_1=read_arr(11, np.float32).reshape(64, 256),
        b_b1_1=read_arr(5, np.float32),
        ln1_g=read_arr(30, np.float32),
        ln1_b=read_arr(29, np.float32),
        w_b1_2=read_arr(10, np.float32).reshape(20, 64),
        b_b1_2=read_arr(4, np.float32),
        w_b2_1=read_arr(9, np.float32).reshape(128, 256),
        b_b2_1=read_arr(3, np.float32),
        ln2_g=read_arr(28, np.float32),
        ln2_b=read_arr(27, np.float32),
        w_b2_2=read_arr(8, np.float32).reshape(64, 128),
        b_b2_2=read_arr(2, np.float32),
        ln3_g=read_arr(26, np.float32),
        ln3_b=read_arr(25, np.float32),
        w_b2_3=read_arr(7, np.float32).reshape(43, 64),
        b_b2_3=read_arr(1, np.float32),
        perm63=read_arr(24, np.int32),
        scale63=read_arr(23, np.float32),
        eps=float(eps_arr[0]) if eps_arr.size else 1e-6,
        w_t1=read_arr(20, np.float32).reshape(128, 12),
        b_t1=read_arr(39, np.float32),
        w_t2=read_arr(19, np.float32).reshape(128, 128),
        b_t2=read_arr(40, np.float32),
        w_t3=read_arr(18, np.float32).reshape(64, 128),
        b_t3=read_arr(41, np.float32),
        w_t4=read_arr(17, np.float32).reshape(5, 64),
        b_t4=read_arr(42, np.float32),
    )


def _ln_gelu(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = float(np.mean(x))
    var = float(np.mean((x - mean) ** 2))
    v = (x - mean) / math.sqrt(var + eps) * gamma + beta
    return 0.5 * v * (1.0 + np.tanh(_SQRT_2_OVER_PI * (v + 0.044715 * v * v * v)))


class OpenXRExpressionMapper:
    """Fast pure-NumPy 383 PCA -> 68 OpenXR blendshape mapper (~0.08 ms)."""

    def __init__(self, model_path: Path):
        self.w = _parse_mapper_tflite(model_path.read_bytes())

    def map(self, pca_expression_383: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        w = self.w
        x = np.asarray(pca_expression_383, dtype=np.float32).reshape(-1)

        # Face slices: [0:50], [100:150], [200:350]
        x250 = np.concatenate([x[0:50], x[100:150], x[200:350]])
        h0 = _ln_gelu(w.w_in @ x250 + w.b_in, w.ln0_g, w.ln0_b, w.eps)

        b1 = _ln_gelu(w.w_b1_1 @ h0 + w.b_b1_1, w.ln1_g, w.ln1_b, w.eps)
        b1_out = w.w_b1_2 @ b1 + w.b_b1_2

        b2 = _ln_gelu(w.w_b2_1 @ h0 + w.b_b2_1, w.ln2_g, w.ln2_b, w.eps)
        b2 = _ln_gelu(w.w_b2_2 @ b2 + w.b_b2_2, w.ln3_g, w.ln3_b, w.eps)
        b2_out = w.w_b2_3 @ b2 + w.b_b2_3

        raw63 = np.concatenate([b1_out, b2_out])[w.perm63]
        sig63 = 1.0 / (1.0 + np.exp(-np.clip(raw63, -40.0, 40.0)))
        face63 = np.clip(sig63 * 1.5 * w.scale63, 0.0, 1.0)

        # Tongue branch: [350:362]
        t = x[350:362]
        t = np.maximum(0.0, w.w_t1 @ t + w.b_t1)
        t = np.maximum(0.0, w.w_t2 @ t + w.b_t2)
        t = np.maximum(0.0, w.w_t3 @ t + w.b_t3)
        t_out = w.w_t4 @ t + w.b_t4
        tongue5 = 1.0 / (1.0 + np.exp(-np.clip(t_out, -40.0, 40.0)))

        out = np.empty(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32)
        out[:63] = face63
        out[63:] = tongue5
        return out, (time.perf_counter() - t0) * 1000.0


def apply_eye_look_converter(
    params: np.ndarray, left_eye_rotvec: np.ndarray, right_eye_rotvec: np.ndarray
) -> None:
    up_scale = 1.0 / math.radians(15.0)
    down_scale = 1.0 / math.radians(30.0)
    in_scale = 1.0 / math.radians(30.0)
    out_scale = 1.0 / math.radians(35.0)
    cutoff = 0.5

    lx, ly, _ = rotvec_to_extrinsic_xyz(float(left_eye_rotvec[0]), float(left_eye_rotvec[1]), float(left_eye_rotvec[2]))
    rx, ry, _ = rotvec_to_extrinsic_xyz(float(right_eye_rotvec[0]), float(right_eye_rotvec[1]), float(right_eye_rotvec[2]))

    damp_l = max(0.0, 1.0 - max(0.0, float(params[OpenXRIdx.EYES_CLOSED_L]) - cutoff) / (1.0 - cutoff))
    params[OpenXRIdx.EYES_LOOK_DOWN_L] = _clamp01(lx * down_scale * damp_l)
    params[OpenXRIdx.EYES_LOOK_UP_L] = _clamp01(-lx * up_scale * damp_l)
    params[OpenXRIdx.EYES_LOOK_LEFT_L] = _clamp01(ly * out_scale * damp_l)
    params[OpenXRIdx.EYES_LOOK_RIGHT_L] = _clamp01(-ly * in_scale * damp_l)
    params[OpenXRIdx.EYES_CLOSED_L] = max(
        0.0, float(params[OpenXRIdx.EYES_CLOSED_L]) - cutoff * float(params[OpenXRIdx.EYES_LOOK_DOWN_L])
    )

    damp_r = max(0.0, 1.0 - max(0.0, float(params[OpenXRIdx.EYES_CLOSED_R]) - cutoff) / (1.0 - cutoff))
    params[OpenXRIdx.EYES_LOOK_DOWN_R] = _clamp01(rx * down_scale * damp_r)
    params[OpenXRIdx.EYES_LOOK_UP_R] = _clamp01(-rx * up_scale * damp_r)
    params[OpenXRIdx.EYES_LOOK_LEFT_R] = _clamp01(ry * in_scale * damp_r)
    params[OpenXRIdx.EYES_LOOK_RIGHT_R] = _clamp01(-ry * out_scale * damp_r)
    params[OpenXRIdx.EYES_CLOSED_R] = max(
        0.0, float(params[OpenXRIdx.EYES_CLOSED_R]) - cutoff * float(params[OpenXRIdx.EYES_LOOK_DOWN_R])
    )


class OpenXRSignalPostprocessor:
    """Port of Google's OpenXR tongue, selective smoothing, and eye-wink postprocessors."""

    def __init__(self) -> None:
        self._tongue_hist: list[float] = []
        self._prev: np.ndarray | None = None
        self._smoothed = np.zeros(OPENXR_BLENDSHAPE_COUNT, dtype=np.float32)

    def reset(self) -> None:
        self._tongue_hist.clear()
        self._prev = None
        self._smoothed.fill(0.0)

    def process(
        self,
        raw_openxr: np.ndarray,
        left_eye_rotvec: np.ndarray,
        right_eye_rotvec: np.ndarray,
        enabled: bool = True,
        smoothing_alpha: float = 0.25,
        static_image: bool = False,
    ) -> np.ndarray:
        """
        `static_image=True` keeps only the per-image rules (tongue/jaw limits, wink) and
        neither reads nor leaves temporal state, so results do not depend on earlier images.
        """
        if static_image:
            self.reset()
            smoothing_alpha = 0.0
        out = np.asarray(raw_openxr, dtype=np.float32).copy()
        apply_eye_look_converter(out, left_eye_rotvec, right_eye_rotvec)

        if enabled:
            self._apply_tongue(out)
            self._apply_selective_smoothing(out)
            self._apply_eye_wink(out)

        alpha = max(0.0, min(0.85, float(smoothing_alpha)))
        if self._prev is None:
            self._prev = out.copy()
            self._smoothed[:] = out
        else:
            alphas = np.full(OPENXR_BLENDSHAPE_COUNT, alpha, dtype=np.float32)
            alphas[OpenXRIdx.EYES_CLOSED_L] = alpha * 0.4
            alphas[OpenXRIdx.EYES_CLOSED_R] = alpha * 0.4
            self._smoothed = self._smoothed * alphas + out * (1.0 - alphas)
            self._prev[:] = out

        result = self._smoothed.copy()
        if static_image:
            self.reset()
        return result

    def _apply_tongue(self, out: np.ndarray) -> None:
        self._tongue_hist.append(float(out[OpenXRIdx.TONGUE_OUT]))
        if len(self._tongue_hist) > 3:
            self._tongue_hist.pop(0)
        if len(self._tongue_hist) == 3:
            a, b, c = self._tongue_hist
            out[OpenXRIdx.TONGUE_OUT] = max(min(a, b), min(max(a, b), c))

        self._open_mouth_for_tongue(out, OpenXRIdx.TONGUE_DOWN, 0.45, 0.15, 0.30)
        self._open_mouth_for_tongue(out, OpenXRIdx.TONGUE_UP, 0.55, 0.10, 0.25)

        new_tout = min(float(out[OpenXRIdx.JAW_DROP]) / 0.3, float(out[OpenXRIdx.TONGUE_OUT]))
        sq = new_tout * new_tout
        out[OpenXRIdx.TONGUE_OUT] = _clamp01(new_tout)
        out[OpenXRIdx.TONGUE_DOWN] = _clamp01(min(float(out[OpenXRIdx.TONGUE_DOWN]), sq))
        out[OpenXRIdx.TONGUE_UP] = _clamp01(min(float(out[OpenXRIdx.TONGUE_UP]), sq))
        out[OpenXRIdx.LIPS_TOWARD] = _clamp01(
            min(float(out[OpenXRIdx.LIPS_TOWARD]), max(0.0, 1.0 - new_tout / 0.5))
        )

    @staticmethod
    def _open_mouth_for_tongue(
        out: np.ndarray, idx: int, min_jaw: float, lo: float, hi: float
    ) -> None:
        if out[OpenXRIdx.JAW_DROP] < min_jaw and (out[OpenXRIdx.TONGUE_OUT] > lo or out[idx] > lo):
            t = _clamp01((max(float(out[idx]), float(out[OpenXRIdx.TONGUE_OUT])) - lo) / (hi - lo))
            out[OpenXRIdx.JAW_DROP] = max(
                float(out[OpenXRIdx.JAW_DROP]),
                t * min_jaw + (1.0 - t) * float(out[OpenXRIdx.JAW_DROP]),
            )

    def _apply_selective_smoothing(self, out: np.ndarray) -> None:
        if self._prev is None:
            return
        max_smooth = 0.8
        momentum = 0.75
        for idx in (OpenXRIdx.JAW_DROP, OpenXRIdx.TONGUE_OUT):
            curr = float(out[idx])
            prev = float(self._prev[idx])
            inner_max = max(abs(0.5 - curr), abs(0.5 - prev), momentum * abs(0.5 - 0.5 * (prev + curr)))
            clamped = _clamp01(2.0 * inner_max)
            sf = (1.0 - clamped) ** 2 * max_smooth
            out[idx] = prev * sf + curr * (1.0 - sf)

    @staticmethod
    def _apply_eye_wink(out: np.ndarray) -> None:
        for closed_idx, tight_idx in (
            (OpenXRIdx.EYES_CLOSED_L, OpenXRIdx.LID_TIGHTENER_L),
            (OpenXRIdx.EYES_CLOSED_R, OpenXRIdx.LID_TIGHTENER_R),
        ):
            sig = min(1.0, float(out[closed_idx]) + 0.5 * float(out[tight_idx]))
            ramp = _clamp01((sig - 0.56) / (0.72 - 0.56))
            smooth = ramp * ramp * (3.0 - 2.0 * ramp)
            out[closed_idx] = _clamp01(float(out[closed_idx]) * (1.0 - smooth) + smooth)
