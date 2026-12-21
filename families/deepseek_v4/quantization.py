# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native MXFP4 (E2M1 + UE8M0) and 128x128 block-FP8 (E4M3 + UE8M0) TensorRT graph ops.

Design goals:
- Keep routed expert weights packed at native MXFP4 (E2M1 two-per-byte + UE8M0 per-32 scales).
- Gather ONLY the ``top_k`` selected experts before unpacking, so inactive experts are never
  materialized or dequantized at runtime and TensorRT cannot constant-fold them to BF16.
- Keep 128x128 block-FP8 weights packed as FP8 E4M3 with row-expanded BF16 block scales
  multiplied by a runtime-dependent unit factor to prevent constant-folding to BF16.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np

from .checkpoint import BF16, BlockFP8Weight, MXFP4ExpertStack

E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def e2m1_byte_lut() -> np.ndarray:
    """[256, 2] float32 LUT mapping each packed byte to (low_nibble_e2m1, high_nibble_e2m1)."""
    indices = np.arange(256, dtype=np.uint32)
    low = E2M1_TABLE[indices & 0xF]
    high = E2M1_TABLE[(indices >> 4) & 0xF]
    return np.ascontiguousarray(np.stack([low, high], axis=-1), dtype=np.float32)


def e8m0_scale_lut() -> np.ndarray:
    """[256] float32 LUT mapping each UE8M0 byte u (0..254) to 2^(u - 127); 255 -> 0.0."""
    scales = np.zeros(256, dtype=np.float32)
    exponents = np.arange(255, dtype=np.float32) - np.float32(127.0)
    scales[:255] = np.exp2(exponents).astype(np.float32)
    return np.ascontiguousarray(scales)


def dequantize_mxfp4_numpy(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Bit-exact numpy reference dequantization of MXFP4 [..., out, in//2] + [..., out, in//32]."""
    if packed.dtype != np.uint8 or scale.dtype != np.uint8:
        raise ValueError("MXFP4 packed bytes and scales must be uint8")
    if (scale == 0xFF).any():
        raise ValueError("Invalid E8M0 NaN byte 0xFF in scale")
    lut = e2m1_byte_lut()
    s_lut = e8m0_scale_lut()
    values = lut[packed].reshape(*packed.shape[:-1], -1, 32)
    scales = s_lut[scale][..., None]
    return (values * scales).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def dequantize_block_fp8_numpy(weight: BlockFP8Weight) -> np.ndarray:
    """Bit-exact numpy reference dequantization of 128x128 block-FP8 (E4M3 + UE8M0)."""
    bm, bn = weight.block_size
    out_dim, in_dim = weight.weight.shape
    w_f32 = weight.weight.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    s_f32 = e8m0_scale_lut()[weight.scale]
    s_full = np.repeat(np.repeat(s_f32, bm, axis=0), bn, axis=1)[:out_dim, :in_dim]
    return w_f32 * s_full


def expand_block_scale_to_mxfp8(weight: BlockFP8Weight) -> np.ndarray:
    """Bit-exact expansion of [out//bm, in//bn] UE8M0 block scale to [out, in//32] MXFP8 UE8M0."""
    bm, bn = weight.block_size
    out_dim, in_dim = weight.weight.shape
    if bn % 32 != 0 or in_dim % 32 != 0:
        raise ValueError(f"MXFP8 expansion requires block_n and in_dim divisible by 32: {bn}, {in_dim}")
    s_rows = np.repeat(weight.scale, bm, axis=0)[:out_dim, :]
    s_cols = np.repeat(s_rows, bn // 32, axis=1)[:, : in_dim // 32]
    return np.ascontiguousarray(s_cols, dtype=np.uint8)


def pack_u8_as_i32(array: np.ndarray) -> np.ndarray:
    """Reinterpret contiguous uint8 [..., K] (K % 4 == 0) as little-endian int32 [..., K // 4].

    TensorRT treats INT8 constants as quantized tensors and rejects them upstream of Gather.
    Ordinary INT32 constants store the exact same bytes with zero size overhead.
    """
    if array.dtype != np.uint8 or array.shape[-1] % 4 != 0:
        raise ValueError(f"Expected uint8 with last dim divisible by 4, got {array.dtype} {array.shape}")
    contig = np.ascontiguousarray(array)
    return np.ascontiguousarray(contig.view("<i4").reshape(*contig.shape[:-1], contig.shape[-1] // 4))


def _unpack_i32_to_u8_indices(g, words):
    """Unpack int32 [...] -> int32 [..., 4] with unsigned byte values 0..255."""
    import tensorrt as trt

    ew = trt.ElementWiseOperation
    rank = len(words.shape)
    # Handle negative int32 (MSB set, bit 31 = 1) via unsigned-equivalent arithmetic:
    # For signed 32-bit int w: low 3 bytes = (w & 0xFFFFFF) via unsigned split on sign bit.
    # Specifically: neg = (w < 0); u_adj = select(neg, w + 2^31 (via w - INT32_MIN), w).
    # Wait: in 32-bit signed int, w - (-2147483648) wraps identically to clearing bit 31!
    # Even simpler and completely overflow-free: treat as int64 (TensorRT supports int64)!
    w64 = g.cast(words, trt.int64)
    mask32 = g.const(np.full((1,) * rank, 1 << 32, dtype=np.int64))
    zero64 = g.const(np.full((1,) * rank, 0, dtype=np.int64))
    neg = g.ew(w64, zero64, ew.LESS)
    u64 = g.net.add_select(neg, g.ew(w64, mask32, ew.SUM), w64).get_output(0)
    u64_exp = g.reshape(u64, (*words.shape, 1))
    divisors = g.const(
        np.array([1, 256, 65536, 16777216], dtype=np.int64).reshape((1,) * rank + (4,))
    )
    shifted = g.ew(u64_exp, divisors, ew.FLOOR_DIV)
    byte_mod = g.const(np.full((1,) * (rank + 1), 256, dtype=np.int64))
    q = g.ew(shifted, byte_mod, ew.FLOOR_DIV)
    rem = g.ew(shifted, g.ew(q, byte_mod, ew.PROD), ew.SUB)
    return g.cast(rem, trt.int32)


def gather_mxfp4_experts_bf16(
    g,
    stack: MXFP4ExpertStack,
    expert_ids,
    byte_lut_tensor,
    e8m0_lut_tensor,
):
    """Gather ONLY ``expert_ids`` [top_k] from packed MXFP4 experts and unpack to BF16 [top_k, out, in]."""
    import tensorrt as trt

    top_k = expert_ids.shape[0]
    _, out_dim, half_in = stack.packed.shape
    in_dim = half_in * 2
    n_groups = in_dim // 32

    w_words = g.const(pack_u8_as_i32(stack.packed))
    s_words = g.const(pack_u8_as_i32(stack.scale))

    sel_w_words = g.net.add_gather(w_words, expert_ids, 0).get_output(0)  # [top_k, out, in//8]
    sel_s_words = g.net.add_gather(s_words, expert_ids, 0).get_output(0)  # [top_k, out, in//128]

    # Unpack int32 words -> uint8 indices 0..255
    sel_w_bytes = g.reshape(_unpack_i32_to_u8_indices(g, sel_w_words), (top_k, out_dim, half_in))
    sel_s_bytes = g.reshape(_unpack_i32_to_u8_indices(g, sel_s_words), (top_k, out_dim, n_groups))

    # LUT gather: [top_k, out, in//2, 2] -> [top_k, out, in//32, 32]
    vals = g.net.add_gather(byte_lut_tensor, sel_w_bytes, 0).get_output(0)
    vals = g.reshape(vals, (top_k, out_dim, n_groups, 32))

    # Scale LUT gather: [top_k, out, in//32, 1]
    scales = g.net.add_gather(e8m0_lut_tensor, sel_s_bytes, 0).get_output(0)
    scales = g.reshape(scales, (top_k, out_dim, n_groups, 1))

    dequant = g.ew(vals, scales, trt.ElementWiseOperation.PROD)
    return g.cast(g.reshape(dequant, (top_k, out_dim, in_dim)), trt.bfloat16)


def make_runtime_one(g, anchor_int32):
    """A [1] float32 tensor equal to 1.0 at runtime, dependent on an input so TRT won't fold DQ."""
    import tensorrt as trt

    ew = trt.ElementWiseOperation
    first = g.net.add_slice(anchor_int32, (0,), (1,), (1,)).get_output(0)
    zero = g.ew(g.cast(first, trt.float32), g.const(np.zeros((1,), dtype=np.float32)), ew.PROD)
    return g.ew(zero, g.const(np.ones((1,), dtype=np.float32)), ew.SUM)


def block_fp8_weight_bf16(g, weight: BlockFP8Weight, runtime_one_f32):
    """Dequantize 128x128 block-FP8 (E4M3 + UE8M0) to BF16 without constant-folding to BF16.

    Expands block scales along rows to ``[out, in // block_n]`` BF16 and multiplies by
    ``runtime_one_f32`` so TensorRT retains FP8 weight constants in the serialized engine plan.
    """
    import tensorrt as trt

    out_dim, in_dim = weight.weight.shape
    bm, bn = weight.block_size
    s_f32 = e8m0_scale_lut()[weight.scale]
    s_rows = np.repeat(s_f32, bm, axis=0)[:out_dim, :]  # [out, in // bn]
    if in_dim % bn != 0 or s_rows.shape != (out_dim, in_dim // bn):
        raise ValueError(f"Block-FP8 shape {(out_dim, in_dim)} incompatible with block {(bm, bn)}")
    g._keep.append(weight.weight)
    w_const = g.net.add_constant(
        (out_dim, in_dim),
        trt.Weights(trt.DataType.FP8, weight.weight.ctypes.data, weight.weight.size),
    ).get_output(0)
    s_const = g.const(np.ascontiguousarray(s_rows, dtype=BF16))
    one_bf16 = g.reshape(g.cast(runtime_one_f32, trt.bfloat16), (1, 1))
    s_runtime = g.ew(s_const, one_bf16, trt.ElementWiseOperation.PROD)
    dq = g.net.add_dequantize(w_const, s_runtime, trt.bfloat16)
    dq.axis = 1
    return dq.get_output(0)


def linear_bf16_or_fp8(
    g, x, weight: np.ndarray | BlockFP8Weight, runtime_one_f32, out_dtype=None
):
    """Apply ``x @ W^T`` for either a dense BF16 weight or a packed 128x128 block-FP8 weight."""
    import tensorrt as trt

    if out_dtype is None:
        out_dtype = trt.bfloat16
    if isinstance(weight, BlockFP8Weight):
        w = block_fp8_weight_bf16(g, weight, runtime_one_f32)
    else:
        w = g.const(np.asarray(weight, dtype=BF16))
    rank = len(x.shape)
    if rank > 2:
        w = g.reshape(w, (1,) * (rank - 2) + tuple(w.shape))
    mm = g.net.add_matrix_multiply(
        g.cast(x, trt.bfloat16), trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    return g.cast(mm, out_dtype)
