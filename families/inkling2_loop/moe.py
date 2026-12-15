# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoE routing, NVFP4/MXFP8 expert bundle packing, and shared TRT expert engines."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import SafetensorsCheckpoint
from .config import Inkling2LoopTextConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .trt_ops import TrtGraph

NVFP4_MAGIC = b"I2N4"
MXFP8_MAGIC = b"I2M8"

_E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
# Exact midpoint between 0x1.fefffep127 (largest FP32 that rounds to finite BF16 0x1.fep127) and
# 0x1.ff0000p127 (rounds to BF16 +inf). Because q (<=3b) * scale (<=4b) * factor (<=24b) has <=31
# significant bits, the FP64 product is exact under all rounding modes and >= cutoff matches
# round-to-nearest-even FP32 -> BF16 overflow identically.
_NVFP4_BF16_OVERFLOW_CUTOFF = float.fromhex("0x1.feffffp127")
_FP4_BYTE_MAX_ABS = np.maximum(
    np.abs(_E2M1_TABLE[np.arange(256) & 0xF]),
    np.abs(_E2M1_TABLE[np.arange(256) >> 4]),
).astype(np.float64)


def _build_fp8_e4m3_abs_lut() -> np.ndarray:
    """(256,) FP64 LUT mapping raw FP8_E4M3 bytes (0..255) to abs magnitude (NaN for 0x7F/0xFF)."""
    lut = np.empty(256, dtype=np.float64)
    for b in range(256):
        u = b & 0x7F
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        if exp == 0xF and mant == 0x7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_ABS_LUT = _build_fp8_e4m3_abs_lut()
_E8M0_U8_FP64_LUT = np.where(
    np.arange(256) == 255,
    np.nan,
    np.ldexp(1.0, np.where(np.arange(256) == 255, 0, np.arange(256) - 127)),
).astype(np.float64)


def _validate_nvfp4_decoded_range(
    packed: np.ndarray,
    scale: np.ndarray,
    factor: np.ndarray,
    layer_idx: int,
    name: str,
) -> None:
    """Reject NVFP4 blocks whose RN-FP32 decoded weight `(q * scale) * factor` overflows BF16."""
    f64 = factor.astype(np.float64)
    suspect_experts = np.flatnonzero((6.0 * 448.0) * f64 >= _NVFP4_BF16_OVERFLOW_CUTOFF)
    if suspect_experts.size == 0:
        return
    e, rows, blocks = scale.shape
    packed_blk = packed.reshape(e, rows, blocks, 8)
    for ei in suspect_experts:
        fi = float(f64[ei])
        blk_scale = _FP8_E4M3_ABS_LUT[scale[ei]]
        sr, sb = np.nonzero((6.0 * blk_scale) * fi >= _NVFP4_BF16_OVERFLOW_CUTOFF)
        if sr.size == 0:
            continue
        for start in range(0, sr.size, 4096):
            r_slice = sr[start : start + 4096]
            b_slice = sb[start : start + 4096]
            max_q = _FP4_BYTE_MAX_ABS[packed_blk[ei, r_slice, b_slice]].max(axis=-1)
            decoded_max = (max_q * blk_scale[r_slice, b_slice]) * fi
            if not np.all(np.isfinite(decoded_max)) or np.any(
                decoded_max >= _NVFP4_BF16_OVERFLOW_CUTOFF
            ):
                raise ValueError(
                    f"Decoded NVFP4 {name} weights overflow FP32/BF16 range in layer {layer_idx}"
                )


def _validate_mxfp8_decoded_range(
    weight: np.ndarray,
    scale: np.ndarray,
    layer_idx: int,
    name: str,
) -> None:
    """Reject MXFP8 blocks whose decoded weight `w * 2^(e8m0 - 127)` overflows FP32/BF16."""
    # Any scale byte < 245 has 2^(scale - 127) * 448 <= 2^117 * 448 < 1e38 < cutoff.
    e, rows, blocks = scale.shape
    weight_blk = weight.reshape(e, rows, blocks, 32)
    for ei in range(e):
        scale_e = scale[ei]
        if int(np.max(scale_e)) < 245:
            continue
        sr, sb = np.nonzero(scale_e >= 245)
        for start in range(0, sr.size, 4096):
            r_slice = sr[start : start + 4096]
            b_slice = sb[start : start + 4096]
            blk_max_w = _FP8_E4M3_ABS_LUT[weight_blk[ei, r_slice, b_slice]].max(axis=-1)
            blk_scale = _E8M0_U8_FP64_LUT[scale_e[r_slice, b_slice]]
            decoded_max = blk_max_w * blk_scale
            if not np.all(np.isfinite(decoded_max)) or np.any(
                decoded_max >= _NVFP4_BF16_OVERFLOW_CUTOFF
            ):
                raise ValueError(
                    f"Decoded MXFP8 {name} weights overflow FP32/BF16 range in layer {layer_idx}"
                )


def _signed_i8_to_u8() -> np.ndarray:
    """Unsigned byte values corresponding to signed int8 values -128..127."""
    return (np.arange(-128, 128, dtype=np.int32) & 0xFF).astype(np.int32)


def build_fp4_byte_lut() -> np.ndarray:
    """(256, 2) FP32 LUT indexed by `int32(packed_i8) + 128` -> `(even_val, odd_val)`."""
    u = _signed_i8_to_u8()
    return np.stack([_E2M1_TABLE[u & 0xF], _E2M1_TABLE[u >> 4]], axis=-1).astype(np.float32)


def build_e8m0_lut() -> np.ndarray:
    """(256,) FP32 LUT indexed by `int32(e8m0_i8) + 128` -> `2^(u - 127)`."""
    u = _signed_i8_to_u8()
    safe_exp = np.where(u == 255, 0, u - 127)
    return np.where(u == 255, 0.0, np.ldexp(np.ones_like(u, dtype=np.float32), safe_exp)).astype(
        np.float32
    )


def deinterleave_w13(arr: np.ndarray) -> np.ndarray:
    """De-interleave `[gate_0, up_0, gate_1, up_1, ...]` along axis 1 into `[gate..., up...]`."""
    e, rows, cols = arr.shape
    return np.ascontiguousarray(
        arr.reshape(e, rows // 2, 2, cols).transpose(0, 2, 1, 3).reshape(e, rows, cols)
    )


def detect_expert_format(checkpoint: SafetensorsCheckpoint, layer_idx: int) -> str:
    prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
    if checkpoint.has(f"{prefix}.w13_weight_amax"):
        return "nvfp4"
    if checkpoint.has(f"{prefix}.w13_weight_scale"):
        return "mxfp8"
    raise ValueError(f"Unsupported expert weight format for layer {layer_idx}")


def nvfp4_expert_record_bytes(cfg: Inkling2LoopTextConfig) -> int:
    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    return (
        4  # magic
        + (2 * inter) * (h // 2)  # w13_packed (int8)
        + (2 * inter) * (h // 16)  # w13_scale (fp8_e4m3)
        + 4  # w13_factor (fp32 = amax / denominator)
        + h * (inter // 2)  # w2_packed (int8)
        + h * (inter // 16)  # w2_scale (fp8_e4m3)
        + 4  # w2_factor (fp32 = amax / denominator)
    )


def mxfp8_expert_record_bytes(cfg: Inkling2LoopTextConfig) -> int:
    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    return (
        4  # magic
        + (2 * inter) * h  # w13_fp8 (fp8_e4m3)
        + (2 * inter) * (h // 32)  # w13_scale (int8 E8M0)
        + h * inter  # w2_fp8 (fp8_e4m3)
        + h * (inter // 32)  # w2_scale (int8 E8M0)
    )


def write_layer_experts(
    checkpoint: SafetensorsCheckpoint,
    writer,
    cfg: Inkling2LoopTextConfig,
    layer_idx: int,
) -> str:
    """Pack one layer's 128 routed experts into `experts.{layer_idx}` as fixed-stride records."""
    fmt = detect_expert_format(checkpoint, layer_idx)
    prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
    e = cfg.n_routed_experts
    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size

    if fmt == "nvfp4":
        if h % 16 != 0 or inter % 16 != 0:
            raise ValueError(
                "NVFP4 experts require hidden_size and moe_intermediate_size divisible by 16"
            )
        w13_q = deinterleave_w13(
            checkpoint.raw_bytes_u8(
                f"{prefix}.w13_weight", (e, 2 * inter, h // 2), allowed_dtypes=("U8",)
            )
        )
        w13_s = deinterleave_w13(
            checkpoint.raw_bytes_u8(
                f"{prefix}.w13_weight_scale", (e, 2 * inter, h // 16), allowed_dtypes=("F8_E4M3",)
            )
        )
        w13_amax = checkpoint.fp32(f"{prefix}.w13_weight_amax", (e,))
        w13_denom = float(checkpoint.fp32(f"{prefix}.w13_weight_outer_scale_denominator", (1,))[0])
        if not np.isfinite(w13_denom) or w13_denom <= 0.0:
            raise ValueError(
                f"Invalid w13_weight_outer_scale_denominator in layer {layer_idx}: {w13_denom}"
            )
        with np.errstate(over="ignore"):
            w13_factor = (w13_amax.astype(np.float64) / w13_denom).astype(np.float32)
        if not np.all(np.isfinite(w13_factor)) or np.any(w13_factor < 0.0):
            raise ValueError(f"Non-finite or negative NVFP4 w13 factor in layer {layer_idx}")
        if np.any((w13_s & 0x7F) == 0x7F):
            raise ValueError(f"NaN FP8 scale byte in NVFP4 w13_weight_scale for layer {layer_idx}")
        _validate_nvfp4_decoded_range(w13_q, w13_s, w13_factor, layer_idx, "w13")

        w2_q = checkpoint.raw_bytes_u8(
            f"{prefix}.w2_weight", (e, h, inter // 2), allowed_dtypes=("U8",)
        )
        w2_s = checkpoint.raw_bytes_u8(
            f"{prefix}.w2_weight_scale", (e, h, inter // 16), allowed_dtypes=("F8_E4M3",)
        )
        w2_amax = checkpoint.fp32(f"{prefix}.w2_weight_amax", (e,))
        w2_denom = float(checkpoint.fp32(f"{prefix}.w2_weight_outer_scale_denominator", (1,))[0])
        if not np.isfinite(w2_denom) or w2_denom <= 0.0:
            raise ValueError(
                f"Invalid w2_weight_outer_scale_denominator in layer {layer_idx}: {w2_denom}"
            )
        with np.errstate(over="ignore"):
            w2_factor = (w2_amax.astype(np.float64) / w2_denom).astype(np.float32)
        if not np.all(np.isfinite(w2_factor)) or np.any(w2_factor < 0.0):
            raise ValueError(f"Non-finite or negative NVFP4 w2 factor in layer {layer_idx}")
        if np.any((w2_s & 0x7F) == 0x7F):
            raise ValueError(f"NaN FP8 scale byte in NVFP4 w2_weight_scale for layer {layer_idx}")
        _validate_nvfp4_decoded_range(w2_q, w2_s, w2_factor, layer_idx, "w2")

        with writer.open_section(f"experts.{layer_idx}") as sink:
            for idx in range(e):
                sink.write(NVFP4_MAGIC)
                sink.write(w13_q[idx].tobytes())
                sink.write(w13_s[idx].tobytes())
                sink.write(struct.pack("<f", float(w13_factor[idx])))
                sink.write(w2_q[idx].tobytes())
                sink.write(w2_s[idx].tobytes())
                sink.write(struct.pack("<f", float(w2_factor[idx])))
        return fmt

    if h % 32 != 0 or inter % 32 != 0:
        raise ValueError(
            "MXFP8 experts require hidden_size and moe_intermediate_size divisible by 32"
        )
    w13_q = deinterleave_w13(
        checkpoint.raw_bytes_u8(
            f"{prefix}.w13_weight", (e, 2 * inter, h), allowed_dtypes=("F8_E4M3",)
        )
    )
    w13_s = deinterleave_w13(
        checkpoint.raw_bytes_u8(
            f"{prefix}.w13_weight_scale", (e, 2 * inter, h // 32), allowed_dtypes=("U8",)
        )
    )
    w2_q = checkpoint.raw_bytes_u8(
        f"{prefix}.w2_weight", (e, h, inter), allowed_dtypes=("F8_E4M3",)
    )
    w2_s = checkpoint.raw_bytes_u8(
        f"{prefix}.w2_weight_scale", (e, h, inter // 32), allowed_dtypes=("U8",)
    )
    if np.any((w13_q & 0x7F) == 0x7F) or np.any((w2_q & 0x7F) == 0x7F):
        raise ValueError(f"NaN FP8 weight byte in MXFP8 experts for layer {layer_idx}")
    if np.any(w13_s == 0xFF) or np.any(w2_s == 0xFF):
        raise ValueError(f"Reserved 0xFF E8M0 scale byte in MXFP8 experts for layer {layer_idx}")
    _validate_mxfp8_decoded_range(w13_q, w13_s, layer_idx, "w13")
    _validate_mxfp8_decoded_range(w2_q, w2_s, layer_idx, "w2")

    with writer.open_section(f"experts.{layer_idx}") as sink:
        for idx in range(e):
            sink.write(MXFP8_MAGIC)
            sink.write(w13_q[idx].tobytes())
            sink.write(w13_s[idx].tobytes())
            sink.write(w2_q[idx].tobytes())
            sink.write(w2_s[idx].tobytes())
    return fmt


def _softcapped_swiglu(
    g: TrtGraph, gate_up: trt.ITensor, cfg: Inkling2LoopTextConfig
) -> trt.ITensor:
    """Apply Inkling2LoopSoftcappedSwiGLU to `(M, 2 * I)` -> `(M, I)` BF16."""
    import tensorrt as trt

    inter = cfg.moe_intermediate_size
    m_dim = g.dim0_i64(gate_up)
    size = g.concat([m_dim, g.const(np.array([inter], dtype=np.int64))], axis=0)

    sl_g = g.n.add_slice(gate_up, (0, 0), (1, inter), (1, 1))
    sl_g.set_input(2, size)
    gate = g.cast(sl_g.get_output(0), trt.float32)

    sl_u = g.n.add_slice(gate_up, (0, inter), (1, inter), (1, 1))
    sl_u.set_input(2, size)
    up = g.cast(sl_u.get_output(0), trt.float32)

    act = g.mul(
        g.mul(g.softcap(gate, cfg.mlp_gate_softcap), g.sigmoid(gate)),
        g.softcap(up, cfg.mlp_up_softcap),
    )
    return g.cast(act, trt.bfloat16)


def _fp8_to_fp32(g: TrtGraph, x: trt.ITensor) -> trt.ITensor:
    """Convert an FP8_E4M3 tensor to FP32 via IDequantizeLayer (required by TRT strong typing)."""
    import tensorrt as trt

    dq = g.n.add_dequantize(x, g.const(np.array(1.0, dtype=np.float32)), trt.float32)
    return dq.get_output(0)


def _dequantize_nvfp4_matrix(
    g: TrtGraph,
    packed_i8: trt.ITensor,
    scale_fp8: trt.ITensor,
    factor_fp32: trt.ITensor,
    lut: trt.ITensor,
    rows: int,
    cols: int,
) -> trt.ITensor:
    """Dequantize `(rows, cols // 2)` NVFP4 packed bytes to `(rows, cols)` BF16."""
    import tensorrt as trt

    idx = g.add(g.cast(packed_i8, trt.int32), g.scalar(128, trt.int32, 2))
    unpacked = g.reshape(g.gather(lut, idx, axis=0), (rows, cols // 16, 16))
    blk_scale = g.reshape(_fp8_to_fp32(g, scale_fp8), (rows, cols // 16, 1))
    factor_3d = g.reshape(factor_fp32, (1, 1, 1))
    vals = g.mul(g.mul(unpacked, blk_scale), factor_3d)
    return g.cast(g.reshape(vals, (rows, cols)), trt.bfloat16)


def _dequantize_mxfp8_matrix(
    g: TrtGraph,
    weight_fp8: trt.ITensor,
    scale_i8: trt.ITensor,
    lut: trt.ITensor,
    rows: int,
    cols: int,
) -> trt.ITensor:
    """Dequantize `(rows, cols)` MXFP8 weights to `(rows, cols)` BF16."""
    import tensorrt as trt

    idx = g.add(g.cast(scale_i8, trt.int32), g.scalar(128, trt.int32, 2))
    blk_scale = g.reshape(g.gather(lut, idx, axis=0), (rows, cols // 32, 1))
    vals = g.mul(g.reshape(_fp8_to_fp32(g, weight_fp8), (rows, cols // 32, 32)), blk_scale)
    return g.cast(g.reshape(vals, (rows, cols)), trt.bfloat16)


def build_nvfp4_expert_engine(
    cfg: Inkling2LoopTextConfig,
    max_chunk: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build shared `expert_nvfp4.plan` with prefill (profile 0) and decode (profile 1) profiles."""
    import tensorrt as trt

    from .trt_ops import build_engine

    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size

    def _define(g: TrtGraph) -> None:
        tokens = g.input("tokens", trt.bfloat16, (-1, h))
        w13_packed = g.input("w13_packed", trt.int8, (2 * inter, h // 2))
        w13_scale = g.input("w13_scale", trt.fp8, (2 * inter, h // 16))
        w13_factor = g.input("w13_factor", trt.float32, (1,))
        w2_packed = g.input("w2_packed", trt.int8, (h, inter // 2))
        w2_scale = g.input("w2_scale", trt.fp8, (h, inter // 16))
        w2_factor = g.input("w2_factor", trt.float32, (1,))

        lut = g.const(build_fp4_byte_lut())
        w13_bf16 = _dequantize_nvfp4_matrix(g, w13_packed, w13_scale, w13_factor, lut, 2 * inter, h)
        w2_bf16 = _dequantize_nvfp4_matrix(g, w2_packed, w2_scale, w2_factor, lut, h, inter)

        gate_up = g.linear(tokens, w13_bf16, out_dtype=trt.bfloat16, fp32_accum=False)
        mid = _softcapped_swiglu(g, gate_up, cfg)
        out = g.linear(mid, w2_bf16, out_dtype=trt.bfloat16, fp32_accum=False)
        g.output(out, "result")

    fixed = {
        "w13_packed": ((2 * inter, h // 2), (2 * inter, h // 2), (2 * inter, h // 2)),
        "w13_scale": ((2 * inter, h // 16), (2 * inter, h // 16), (2 * inter, h // 16)),
        "w13_factor": ((1,), (1,), (1,)),
        "w2_packed": ((h, inter // 2), (h, inter // 2), (h, inter // 2)),
        "w2_scale": ((h, inter // 16), (h, inter // 16), (h, inter // 16)),
        "w2_factor": ((1,), (1,), (1,)),
    }
    prefill_opt = min(max_chunk, max(1, max_chunk // 2))
    prefill = {"tokens": ((1, h), (prefill_opt, h), (max_chunk, h)), **fixed}
    decode = {"tokens": ((1, h), (1, h), (1, h)), **fixed}
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def build_mxfp8_expert_engine(
    cfg: Inkling2LoopTextConfig,
    max_chunk: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build shared `expert_mxfp8.plan` with prefill (profile 0) and decode (profile 1) profiles."""
    import tensorrt as trt

    from .trt_ops import build_engine

    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size

    def _define(g: TrtGraph) -> None:
        tokens = g.input("tokens", trt.bfloat16, (-1, h))
        w13_fp8 = g.input("w13_fp8", trt.fp8, (2 * inter, h))
        w13_scale = g.input("w13_scale", trt.int8, (2 * inter, h // 32))
        w2_fp8 = g.input("w2_fp8", trt.fp8, (h, inter))
        w2_scale = g.input("w2_scale", trt.int8, (h, inter // 32))

        lut = g.const(build_e8m0_lut())
        w13_bf16 = _dequantize_mxfp8_matrix(g, w13_fp8, w13_scale, lut, 2 * inter, h)
        w2_bf16 = _dequantize_mxfp8_matrix(g, w2_fp8, w2_scale, lut, h, inter)

        gate_up = g.linear(tokens, w13_bf16, out_dtype=trt.bfloat16, fp32_accum=False)
        mid = _softcapped_swiglu(g, gate_up, cfg)
        out = g.linear(mid, w2_bf16, out_dtype=trt.bfloat16, fp32_accum=False)
        g.output(out, "result")

    fixed = {
        "w13_fp8": ((2 * inter, h), (2 * inter, h), (2 * inter, h)),
        "w13_scale": ((2 * inter, h // 32), (2 * inter, h // 32), (2 * inter, h // 32)),
        "w2_fp8": ((h, inter), (h, inter), (h, inter)),
        "w2_scale": ((h, inter // 32), (h, inter // 32), (h, inter // 32)),
    }
    prefill_opt = min(max_chunk, max(1, max_chunk // 2))
    prefill = {"tokens": ((1, h), (prefill_opt, h), (max_chunk, h)), **fixed}
    decode = {"tokens": ((1, h), (1, h), (1, h)), **fixed}
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def route_experts(
    g: TrtGraph,
    mlp_tokens: trt.ITensor,
    gate_weight_fp32: np.ndarray,
    correction_bias_fp32: np.ndarray,
    cfg: Inkling2LoopTextConfig,
) -> tuple[trt.ITensor, trt.ITensor]:
    """FP32 sigmoid top-k router matching Inkling2LoopTopKRouter."""
    import tensorrt as trt

    logits = g.linear(
        g.cast(mlp_tokens, trt.float32),
        gate_weight_fp32,
        out_dtype=trt.float32,
        fp32_accum=True,
    )  # (T, E)
    scores = g.sigmoid(logits)
    biased = g.add(scores, g.const(correction_bias_fp32.reshape(1, cfg.n_routed_experts)))
    topk = g.n.add_topk(biased, trt.TopKOperation.MAX, cfg.num_experts_per_tok, 1 << 1)
    indices = topk.get_output(1)  # (T, K) int32
    weights = g.gather_elements(scores, indices, axis=1)  # (T, K) fp32
    denom = g.add(
        g.reduce(weights, trt.ReduceOperation.SUM, axis=1, keep_dims=True),
        g.scalar(1.0e-20, trt.float32, 2),
    )
    scaled = g.mul(g.div(weights, denom), g.scalar(cfg.routed_scaling_factor, trt.float32, 2))
    return indices, scaled
