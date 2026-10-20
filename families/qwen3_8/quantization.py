# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-owned NVFP4, FP8 and ModelOpt INT4-AWQ TensorRT graph context.

nvidia/Qwen3.8-27B-NVFP4 is a ModelOpt MIXED_PRECISION export that carries
two quantization schemes side by side:

  NVFP4  MLP projections (gate/up/down) and lm_head: E2M1 values packed two
         per uint8, a per-16-element "<name>.weight_scale" (fp8_e4m3), and a
         global "<name>.weight_scale_2" (fp32).
  FP8    Attention and DeltaNet projections (q, k, v, o, in_proj_qkv,
         in_proj_z, out_proj): float8_e4m3 weights with a single per-tensor
         "<name>.weight_scale" (fp32, no block/global split).

Both schemes also carry a per-tensor "<name>.input_scale" for their
activations.

This module reuses the checkpoint's own quantized bytes directly, bit-exact --
it does NOT dequantize then re-quantize the weight (checkpoint_mapper.py's
dequantized float array is only used by the *unquantized* fallback path, e.g.
the DeltaNet decay/beta projections this checkpoint leaves unquantized).
TensorRT's ``add_dequantize(value, scale)`` computes ``value * scale``, which
is exactly the formula checkpoint_mapper.py's own dequantization helpers use,
so feeding the checkpoint's packed bytes + scales into the graph reconstructs
the identical value the original quantization produced.

Weights are fed in their native checkpoint layout ([out_features, in_features])
rather than transposed to TensorRT's usual [in, out] convention -- transposing
packed sub-byte (NVFP4: 2-per-uint8) data would require a full
unpack/transpose/repack pass. Instead the matmul itself does the transpose
(``MatrixOperation.TRANSPOSE`` on the weight operand).

The Q/DQ pairs below are TensorRT's standard explicit-quantization idiom, not
a literal "dequantize then multiply" at runtime: Myelin's CASK6/CUTLASS SM100
backend recognizes the Quantize/DynamicQuantize -> Dequantize -> MatMul
pattern and fuses it into a native FP4 or FP8 tensor-core GEMM kernel
operating on the packed data directly (verified via IEngineInspector tactic
names, e.g. ``tensorop256x128x64...`` for FP4 and a ``CastMulCast`` ->
``Fc`` kernel pair for FP8) -- nothing gets materialized at full precision in
the built engine or at inference time.

The activation side uses two different mechanisms depending on format:
  - NVFP4: ``add_dynamic_quantize`` (IDynamicQuantizeLayer), because
    blockwise ``add_quantize`` to an FP4 output type is unconditionally
    rejected by Myelin's shape checker; IDynamicQuantizeLayer is the one
    layer type with a fused FP4 tensor-core kernel.
  - FP8: plain ``add_quantize``/``add_dequantize`` (FP8 has no blockwise
    requirement), matching families/qwen's proven FP8 pattern.
Both use the checkpoint's calibrated "<name>.input_scale" as a build-time
constant, since activations are only known at runtime.

``calibrate_qwen3_8_fp8`` below is a separate scheme for the *original*
(unquantized) ``Qwen/Qwen3.8-27B`` BF16 checkpoint: it self-quantizes MLP
(gate/up/down), attention (q/k/v/o), and DeltaNet (in_proj_qkv/in_proj_z/
out_proj) to FP8 on the fly at build time (bit-exact-style scalar scale,
same mechanism as ``_FP8Format`` above, just computed here instead of read
from a checkpoint), using a small one-time-calibrated activation-scale file
bundled with this family instead of a checkpoint-shipped ``input_scale``. See
that function's docstring for why (two other published FP8 checkpoint
formats were tried first and found architecturally unable to reach a real
fused FP8 GEMM kernel).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tensorrt as trt

from .checkpoint_mapper import _open_safetensors, _has_tensor, _get_raw_tensor, _to_numpy_fp32


NVFP4_BLOCK_SIZE = 16

# Real HF tensor names (relative to a layer) that carry calibrated NVFP4
# scales in the checkpoint, paired with the internal weight-dict name used by
# graph_blocks.add_swiglu_mlp / engine_builder.
_NVFP4_MLP_PROJECTIONS = (
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
_NVFP4_LM_HEAD_HF_NAME = "lm_head"
_NVFP4_LM_HEAD_WEIGHT_NAME = "w_lm_head"

# FP8-quantized DeltaNet and attention projections. Decay/beta (in_proj_a,
# in_proj_b) are deliberately excluded: the checkpoint carries no scales for
# them (too small/sensitive to quantize), so they stay in the unquantized
# fallback path automatically (should_quantize() returns False for names not
# in the scales dict).
_FP8_DELTANET_PROJECTIONS = (
    ("linear_attn.in_proj_qkv", "deltanet_in_proj_qkv"),
    ("linear_attn.in_proj_z", "deltanet_z_proj"),
    ("linear_attn.out_proj", "deltanet_out_proj"),
)
_FP8_ATTENTION_SIMPLE_PROJECTIONS = (
    ("self_attn.k_proj", "w_k"),
    ("self_attn.v_proj", "w_v"),
    ("self_attn.o_proj", "w_o"),
)

# Self-quantized FP8 (families/qwen3_8/quantization.py::calibrate_qwen3_8_fp8):
# weight scale is computed on the fly from the original checkpoint's own
# BF16 weights (single scalar per tensor, matching the scheme proven to fuse
# into a real FP8 tensor-core GEMM), and the activation scale is read from a
# one-time-calibrated scales file bundled with this family (see
# calibrate_qwen3_8_fp8's docstring).
_FP8_SELF_QUANTIZED_MLP_PROJECTIONS = (
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
_FP8_ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"

# Passed as IBuilderConfig.build_route by engine_builder.py when
# Qwen38QuantContext.disable_dual_gemm_fusion is set, to work around the
# TRT dual-GEMM fusion bug described above. "-peep:match_dual_gemm" is a
# whitelisted TRT compiler knob (confirmed via
# IBuilderConfig.all_build_routes on the public TensorRT 11.1 wheel).
_DISABLE_DUAL_GEMM_BUILD_ROUTE = "-peep:match_dual_gemm=off"


@dataclass(frozen=True)
class _NVFP4Weight:
    """The checkpoint's own packed NVFP4 weight, reused bit-exact."""

    packed: np.ndarray          # [out_features, in_features // 2] uint8
    block_scale_f8: np.ndarray  # [out_features, in_features // 16] raw fp8_e4m3 bytes (as uint8)
    global_scale: float
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _FP8Weight:
    """The checkpoint's own packed FP8 weight, reused bit-exact."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes (as uint8)
    weight_scale: float | np.ndarray  # per tensor, or one value per output row
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _GroupInt4Weight:
    """Signed INT4 codes, repacked losslessly along contiguous input channels."""

    packed: np.ndarray  # [out, in // 2], low nibble first
    block_scale: np.ndarray  # [out, in // 128]
    pre_quant_scale: np.ndarray | None  # [in], applied to activations, not weights
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _LayerScales:
    input_scale: float | None
    weight: _NVFP4Weight | _FP8Weight | _GroupInt4Weight


class _NVFP4Format:
    name = "nvfp4"

    @staticmethod
    def wrap_matmul(
        network,
        activation,
        scales: _LayerScales,
        *,
        dtype: np.dtype,
        graph_ops,
        keep_alive: list,
    ):
        output_dtype = activation.dtype
        w = scales.weight
        n, k = w.out_features, w.in_features

        # Keep the backing numpy buffers alive until the engine is built --
        # trt.Weights holds a raw pointer into them, not a copy.
        keep_alive.append(w.packed)
        keep_alive.append(w.block_scale_f8)

        def scale_const(value: float):
            return graph_ops.add_constant(
                network, (1,), np.asarray([value], dtype=np.float32), dtype=np.float32
            )

        # --- weight side: reuse the checkpoint's own packed FP4 bytes as-is ---
        w_fp4 = trt.Weights(trt.DataType.FP4, w.packed.ctypes.data, n * k)
        w_const = network.add_constant((n, k), w_fp4).get_output(0)

        w_fp8_bs = trt.Weights(trt.DataType.FP8, w.block_scale_f8.ctypes.data, w.block_scale_f8.size)
        w_bs_const = network.add_constant((n, k // NVFP4_BLOCK_SIZE), w_fp8_bs).get_output(0)

        w_gs = scale_const(w.global_scale)
        # Reconstruct source weights in FP32, then round the complete weight
        # to the compute dtype; rounding the intermediate scale changes codes.
        w_effective_scale = network.add_dequantize(w_bs_const, w_gs, trt.float32)
        w_dequant = network.add_dequantize(w_const, w_effective_scale.get_output(0), trt.float32)
        w_dequant.axis = 1
        w_compute = network.add_cast(w_dequant.get_output(0), output_dtype).get_output(0)

        # --- activation side: dynamic-quantize with the checkpoint's real scale ---
        act_gs = scale_const(scales.input_scale)
        a_dynq = network.add_dynamic_quantize(
            activation, 1, NVFP4_BLOCK_SIZE, trt.DataType.FP4, trt.DataType.FP8
        )
        a_dynq.set_input(1, act_gs)
        a_f4 = a_dynq.get_output(0)
        a_block_scales_f8 = a_dynq.get_output(1)

        # Source quantization uses the FP32 scale; reconstruction first rounds
        # that scale to the compute dtype before multiplying the FP8 block scales.
        reconstruction_scale = network.add_cast(act_gs, output_dtype).get_output(0)
        a_effective_scale = network.add_dequantize(
            a_block_scales_f8, reconstruction_scale, output_dtype
        )
        a_dequant = network.add_dequantize(a_f4, a_effective_scale.get_output(0), output_dtype)
        a_dequant.axis = 1

        output = network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_compute,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return (
            output
            if output.dtype == output_dtype
            else network.add_cast(output, output_dtype).get_output(0)
        )


class _FP8Format:
    name = "fp8"

    @staticmethod
    def wrap_matmul(
        network,
        activation,
        scales: _LayerScales,
        *,
        dtype: np.dtype,
        graph_ops,
        keep_alive: list,
    ):
        output_dtype = activation.dtype
        w = scales.weight
        n, k = w.out_features, w.in_features

        keep_alive.append(w.packed)

        def scale_const(value):
            values = np.asarray(value, dtype=np.float32).reshape(-1)
            return graph_ops.add_constant(network, (values.size,), values, dtype=np.float32)

        # --- weight side: reuse the checkpoint's own packed FP8 bytes as-is ---
        w_fp8 = trt.Weights(trt.DataType.FP8, w.packed.ctypes.data, n * k)
        w_const = network.add_constant((n, k), w_fp8).get_output(0)
        w_scale = scale_const(w.weight_scale)
        w_dequant = network.add_dequantize(w_const, w_scale, output_dtype)
        if np.ndim(w.weight_scale) > 0:  # one scale per output row
            w_dequant.axis = 0

        # --- activation side: quantize with the checkpoint's real scale ---
        act_scale = scale_const(scales.input_scale)
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, output_dtype)

        output = network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return (
            output
            if output.dtype == output_dtype
            else network.add_cast(output, output_dtype).get_output(0)
        )


class _GroupInt4Format:
    name = "group_int4"

    @staticmethod
    def wrap_matmul(network, activation, scales, *, dtype, graph_ops, keep_alive):
        weight = scales.weight
        n, k = weight.out_features, weight.in_features
        output_dtype = activation.dtype
        keep_alive.append(weight.packed)
        raw = trt.Weights(trt.DataType.INT4, weight.packed.ctypes.data, n * k)
        packed = network.add_constant((n, k), raw).get_output(0)

        def constant(values):
            # The source Edge W4A16 flow rounds its scales to FP16 before
            # dequantization and smoothing. Keep that boundary explicitly.
            values = np.ascontiguousarray(values, dtype=np.float16)
            keep_alive.append(values)
            result = network.add_constant(tuple(values.shape), trt.Weights(values)).get_output(0)
            return result if result.dtype == output_dtype else network.add_cast(result, output_dtype).get_output(0)

        scale = constant(weight.block_scale)
        dequant = network.add_dequantize(packed, scale, output_dtype)
        dequant.axis = 1
        if weight.pre_quant_scale is not None:
            smooth = constant(weight.pre_quant_scale.reshape(1, k))
            activation = network.add_elementwise(activation, smooth, trt.ElementWiseOperation.PROD).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE,
            dequant.get_output(0), trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)



def _wrap_matmul(network, activation, scales: _LayerScales, *, dtype, graph_ops, keep_alive):
    if isinstance(scales.weight, _NVFP4Weight):
        fmt = _NVFP4Format
    elif isinstance(scales.weight, _FP8Weight):
        fmt = _FP8Format
    elif isinstance(scales.weight, _GroupInt4Weight):
        fmt = _GroupInt4Format
    else:
        raise TypeError(f"Unsupported quantized weight type: {type(scales.weight)!r}")
    return fmt.wrap_matmul(
        network, activation, scales, dtype=dtype, graph_ops=graph_ops, keep_alive=keep_alive)


@dataclass(frozen=True)
class _Profile:
    scales: dict[str, _LayerScales]

    def should_quantize(self, name: str) -> bool:
        return name in self.scales


@dataclass(frozen=True)
class Qwen38QuantContext:
    profile: _Profile
    graph_ops: Any
    keep_alive: list = None  # type: ignore[assignment]
    disable_dual_gemm_fusion: bool = False

    def __post_init__(self):
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def maybe_quantized_matmul(
        self,
        network,
        lhs,
        lhs_width: int,
        rhs_width: int,
        rhs_weights: np.ndarray,
        weight_name: str,
        dtype: np.dtype = np.float32,
    ):
        if not self.profile.should_quantize(weight_name):
            return self.graph_ops.add_matmul_rhs_constant(
                network, lhs, lhs_width, rhs_width, rhs_weights, dtype=dtype
            )
        return _wrap_matmul(
            network,
            lhs,
            self.profile.scales[weight_name],
            dtype=dtype,
            graph_ops=self.graph_ops,
            keep_alive=self.keep_alive,
        )

    def merged_fp8_matmul(self, network, lhs, weight_names: list[str], dtype: np.dtype = np.float32):
        """One FP8 GEMM for several projections of the same input, outputs side by side.

        The weight rows are concatenated and every projection keeps its own weight scale (one
        scale per output row), so the result equals the separate GEMMs. Needs all weights to be
        FP8 with the same input scale; returns None otherwise.
        """
        scales = [self.profile.scales.get(name) for name in weight_names]
        if any(s is None or not isinstance(s.weight, _FP8Weight) for s in scales):
            return None
        if len({s.input_scale for s in scales}) != 1 or \
                len({s.weight.in_features for s in scales}) != 1:
            return None
        weight = _FP8Weight(
            packed=np.ascontiguousarray(np.concatenate([s.weight.packed for s in scales], axis=0)),
            weight_scale=np.concatenate([
                np.full(s.weight.out_features, s.weight.weight_scale, dtype=np.float32)
                for s in scales]),
            out_features=sum(s.weight.out_features for s in scales),
            in_features=scales[0].weight.in_features)
        return _wrap_matmul(
            network, lhs, _LayerScales(input_scale=scales[0].input_scale, weight=weight),
            dtype=dtype, graph_ops=self.graph_ops, keep_alive=self.keep_alive)


def _read_input_scale(readers, hf_prefix: str) -> float | None:
    key = f"{hf_prefix}.input_scale"
    if not _has_tensor(readers, key):
        return None
    value = _to_numpy_fp32(_get_raw_tensor(readers, key)).reshape(-1)
    if value.size != 1 or not np.isfinite(value[0]) or value[0] <= 0:
        return None
    return float(value[0])


def _read_nvfp4_weight(readers, hf_prefix: str, out_features: int, in_features: int) -> _NVFP4Weight | None:
    weight_key = f"{hf_prefix}.weight"
    block_scale_key = f"{hf_prefix}.weight_scale"
    global_scale_key = f"{hf_prefix}.weight_scale_2"
    if not (
        _has_tensor(readers, weight_key)
        and _has_tensor(readers, block_scale_key)
        and _has_tensor(readers, global_scale_key)
    ):
        return None

    packed_raw = _get_raw_tensor(readers, weight_key)
    packed = packed_raw.numpy() if hasattr(packed_raw, "numpy") else np.asarray(packed_raw)
    packed = np.ascontiguousarray(packed.astype(np.uint8, copy=False))
    if packed.shape != (out_features, in_features // 2):
        raise ValueError(
            f"{weight_key} has shape {packed.shape}, expected "
            f"({out_features}, {in_features // 2})")

    block_scale_raw = _get_raw_tensor(readers, block_scale_key)
    if not hasattr(block_scale_raw, "view"):
        raise TypeError(f"{block_scale_key} is not a torch tensor (fp8 needs a raw byte view)")
    block_scale_f8 = np.ascontiguousarray(
        block_scale_raw.view(torch.uint8).numpy())
    if block_scale_f8.shape != (out_features, in_features // NVFP4_BLOCK_SIZE):
        raise ValueError(
            f"{block_scale_key} has shape {block_scale_f8.shape}, expected "
            f"({out_features}, {in_features // NVFP4_BLOCK_SIZE})")

    global_scale = float(
        _to_numpy_fp32(_get_raw_tensor(readers, global_scale_key)).reshape(-1)[0])

    return _NVFP4Weight(
        packed=packed,
        block_scale_f8=block_scale_f8,
        global_scale=global_scale,
        out_features=out_features,
        in_features=in_features,
    )


def _read_fp8_weight(readers, hf_prefix: str) -> _FP8Weight | None:
    """Read a whole-tensor FP8 weight, inferring shape from the tensor itself."""
    weight_key = f"{hf_prefix}.weight"
    scale_key = f"{hf_prefix}.weight_scale"
    if not (_has_tensor(readers, weight_key) and _has_tensor(readers, scale_key)):
        return None
    raw = _get_raw_tensor(readers, weight_key)
    if getattr(raw, "dtype", None) != torch.float8_e4m3fn:
        raise ValueError(f"{weight_key}: expected FP8 E4M3 weights, not a different packed format")
    if not hasattr(raw, "view"):
        raise TypeError(f"{weight_key} is not a torch tensor (fp8 needs a raw byte view)")
    packed = np.ascontiguousarray(raw.view(torch.uint8).numpy())
    out_features, in_features = packed.shape
    weight_scale = float(_to_numpy_fp32(_get_raw_tensor(readers, scale_key)).reshape(-1)[0])
    return _FP8Weight(
        packed=packed, weight_scale=weight_scale,
        out_features=out_features, in_features=in_features)


def _read_awq_weight(readers, hf_prefix: str) -> _GroupInt4Weight | None:
    """Read ModelOpt W4A16_AWQ, not the unrelated GPTQ/AutoAWQ layouts."""
    key = hf_prefix + ".weight"
    if not _has_tensor(readers, key):
        return None
    raw = _get_raw_tensor(readers, key)
    if raw.dtype != torch.uint8:
        if _has_tensor(readers, hf_prefix + ".weight_scale"):
            raise ValueError(f"{hf_prefix}: AWQ cannot reinterpret a different prepared weight format")
        return None  # An excluded projection retains its ordinary source dtype.
    if raw.ndim != 2 or _has_tensor(readers, hf_prefix + ".weight_scale_2"):
        raise ValueError(f"{hf_prefix}: AWQ requires rank-2 packed UINT8 weights, not NVFP4")
    packed = raw.numpy()
    n, k = packed.shape[0] * 2, packed.shape[1]
    scale = _to_numpy_fp32(_get_raw_tensor(readers, hf_prefix + ".weight_scale"))
    if k % 128 or scale.shape != (n, k // 128):
        raise ValueError(f"{hf_prefix}: AWQ requires group-128 scales with shape {(n, k // 128)}")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"{hf_prefix}: AWQ weight scales must be finite and positive")
    smooth = None
    if _has_tensor(readers, hf_prefix + ".pre_quant_scale"):
        smooth = _to_numpy_fp32(_get_raw_tensor(readers, hf_prefix + ".pre_quant_scale")).reshape(-1)
        if smooth.shape != (k,) or not np.isfinite(smooth).all() or np.any(smooth <= 0):
            raise ValueError(f"{hf_prefix}: AWQ input smoothing scales must be positive with shape {(k,)}")
        smooth = np.ascontiguousarray(smooth)
    # Source bytes contain adjacent OUTPUT rows; TensorRT constants contain
    # adjacent INPUT columns. The two's-complement nibble values never change.
    codes = np.empty((n, k), dtype=np.uint8)
    codes[0::2] = packed & 15
    codes[1::2] = packed >> 4
    contiguous = np.ascontiguousarray(codes[:, 0::2] | (codes[:, 1::2] << 4))
    return _GroupInt4Weight(contiguous, np.ascontiguousarray(scale), smooth, n, k)


def _read_compressed_int4(readers, prefix: str):
    """Repack compressed-tensors offset-binary nibbles as TRT signed INT4; never recalibrate."""
    key = prefix + ".weight_packed"
    if not _has_tensor(readers, key):
        return None
    if any(_has_tensor(readers, prefix + suffix) for suffix in (
            ".weight_g_idx", ".weight_zero_point", ".pre_quant_scale", ".weight")):
        raise ValueError(f"{prefix}: expected symmetric contiguous INT4 groups without a permutation")
    raw = _get_raw_tensor(readers, key)
    shape = _get_raw_tensor(readers, prefix + ".weight_shape")
    if raw.dtype != torch.int32 or raw.ndim != 2 or shape.dtype != torch.int64 or shape.shape != (2,):
        raise ValueError(f"{prefix}: invalid compressed INT4 container or logical shape")
    n, k = map(int, shape.tolist())
    scale = _to_numpy_fp32(_get_raw_tensor(readers, prefix + ".weight_scale"))
    if (min(n, k) <= 0 or k % 128 or tuple(raw.shape) != (n, k // 8)
            or scale.shape != (n, k // 128) or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError(f"{prefix}: expected group-128 INT4 packed weights and positive scales")
    # Each little-endian word contains eight input-channel codes: 0..15 means
    # -8..7. Flip the sign bit of each nibble, retaining order for TRT INT4.
    words = raw.contiguous().numpy().astype("<i4", copy=False)
    packed = np.bitwise_xor(words.view(np.uint8).reshape(n, k // 2), np.uint8(0x88))
    return _GroupInt4Weight(packed, np.ascontiguousarray(scale), None, n, k)


def _read_prepared_weight(readers, hf_prefix: str) -> _NVFP4Weight | _FP8Weight | None:
    """Select the actual checkpoint format, not the projection's usual format."""
    if _has_tensor(readers, f"{hf_prefix}.weight_scale_2"):
        raw = _get_raw_tensor(readers, f"{hf_prefix}.weight")
        if len(raw.shape) != 2 or getattr(raw, "dtype", None) != torch.uint8:
            raise ValueError(f"{hf_prefix}: NVFP4 requires a rank-2 packed UINT8 weight")
        return _read_nvfp4_weight(readers, hf_prefix, raw.shape[0], raw.shape[1] * 2)
    return _read_fp8_weight(readers, hf_prefix)


def _read_prepared_weight_split_q(
    readers, hf_prefix: str, num_heads: int, head_dim: int, *, read_weight=_read_prepared_weight,
):
    """Split Q and gate rows without decoding/requantizing either packed format."""
    weight = read_weight(readers, hf_prefix)
    if weight is None:
        return None, None
    attn_size = num_heads * head_dim
    if weight.out_features != 2 * attn_size:
        raise ValueError(f"{hf_prefix}: Q/gate rows do not match attention dimensions")

    def split(array, gate: bool):
        columns = array.shape[1]
        rows = array.reshape(num_heads, 2 * head_dim, columns)
        selected = rows[:, head_dim:, :] if gate else rows[:, :head_dim, :]
        return np.ascontiguousarray(selected.reshape(attn_size, columns))

    def part(gate: bool):
        fields = {"packed": split(weight.packed, gate), "out_features": attn_size}
        if isinstance(weight, _NVFP4Weight):
            fields["block_scale_f8"] = split(weight.block_scale_f8, gate)
        elif isinstance(weight, _GroupInt4Weight):
            fields["block_scale"] = split(weight.block_scale, gate)
        return replace(weight, **fields)

    return part(False), part(True)


def _read_fp8_weight_split_q(readers, hf_prefix: str, num_heads: int, head_dim: int):
    """Read q_proj and split it into (w_q, w_gate_attn), mirroring
    engine_builder._load_attention_weights' split of the dequantized version.
    Both halves share the original tensor's single weight_scale/input_scale.
    """
    weight_key = f"{hf_prefix}.weight"
    scale_key = f"{hf_prefix}.weight_scale"
    if not (_has_tensor(readers, weight_key) and _has_tensor(readers, scale_key)):
        return None, None
    raw = _get_raw_tensor(readers, weight_key)
    if not hasattr(raw, "view"):
        raise TypeError(f"{weight_key} is not a torch tensor (fp8 needs a raw byte view)")
    packed = np.ascontiguousarray(raw.view(torch.uint8).numpy())  # [2*attn_size, hidden]
    hidden = packed.shape[1]
    attn_size = num_heads * head_dim
    reshaped = packed.reshape(num_heads, 2 * head_dim, hidden)
    q_part = np.ascontiguousarray(reshaped[:, :head_dim, :].reshape(attn_size, hidden))
    gate_part = np.ascontiguousarray(reshaped[:, head_dim:, :].reshape(attn_size, hidden))
    weight_scale = float(_to_numpy_fp32(_get_raw_tensor(readers, scale_key)).reshape(-1)[0])
    q_w = _FP8Weight(packed=q_part, weight_scale=weight_scale,
                      out_features=attn_size, in_features=hidden)
    gate_w = _FP8Weight(packed=gate_part, weight_scale=weight_scale,
                         out_features=attn_size, in_features=hidden)
    return q_w, gate_w


def _quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one (already-upcast-to-fp32) weight tensor to FP8 e4m3 with a
    single scalar scale.

    scale = max(abs(weight)) / 448 (448 is e4m3's largest finite magnitude),
    matching the exact formula families/qwen/quantization.py::_scalar() uses.
    Operates on one already-loaded (small) tensor at a time -- the caller is
    responsible for reading/discarding one projection's weight at a time so
    peak memory stays bounded (see calibrate_qwen3_8_fp8's docstring).
    """
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / 448.0
    fp8_tensor = torch.from_numpy(weight_fp32 / scale).to(torch.float8_e4m3fn)
    packed = np.ascontiguousarray(fp8_tensor.view(torch.uint8).numpy())
    return packed, scale


def _quantize_fp8_weight_split_q(
    weight_fp32: np.ndarray, num_heads: int, head_dim: int,
) -> tuple[_FP8Weight, _FP8Weight]:
    """Quantize a raw BF16 q_proj weight ([2*attn_size, hidden]) to FP8 with a
    single scalar scale shared by both halves, then split it into (w_q,
    w_gate_attn) -- mirroring `_read_fp8_weight_split_q`'s per-head interleave
    split of an already-quantized checkpoint tensor, just computing the FP8
    bytes here instead of reading them.
    """
    attn_size = num_heads * head_dim
    hidden = weight_fp32.shape[1]
    packed, weight_scale = _quantize_fp8_weight(weight_fp32)
    reshaped = packed.reshape(num_heads, 2 * head_dim, hidden)
    q_part = np.ascontiguousarray(reshaped[:, :head_dim, :].reshape(attn_size, hidden))
    gate_part = np.ascontiguousarray(reshaped[:, head_dim:, :].reshape(attn_size, hidden))
    q_w = _FP8Weight(packed=q_part, weight_scale=weight_scale,
                      out_features=attn_size, in_features=hidden)
    gate_w = _FP8Weight(packed=gate_part, weight_scale=weight_scale,
                         out_features=attn_size, in_features=hidden)
    return q_w, gate_w


def calibrate_qwen3_8_fp8(
    model_dir: Path, config, graph_ops, *, readers=None,
) -> Qwen38QuantContext:
    """Build the Q/DQ context for the real, original `Qwen/Qwen3.8-27B` BF16
    checkpoint, self-quantizing MLP (gate/up/down), attention (q/k/v/o), and
    DeltaNet (in_proj_qkv/in_proj_z/out_proj) projections to the same
    scalar-scale FP8 scheme already proven to fuse into a real Blackwell
    tensor-core GEMM (confirmed via RadixArk/Qwen3.8-27B-NVFP4's FP8
    attention/DeltaNet layers -- see this module's history/PR discussion).
    This mirrors the official `Qwen/Qwen3.8-27B-FP8` checkpoint's own choice
    of which layers to quantize (same `modules_to_not_convert` scope: norms,
    lm_head, embeddings, and DeltaNet's decay/beta/gate parameters all stay
    unquantized) -- only the numeric scheme differs, since that checkpoint's
    2D block-scale format is the one that cannot reach a real fused GEMM in
    this stack.

    Two published Qwen3.8-27B-FP8-style checkpoints were evaluated and found
    architecturally unable to reach a real fused FP8 tensor-core GEMM: the
    official checkpoint's 2D 128x128 block-scale format has no matching
    kernel path in TensorRT's public API and dense-GEMM fusion, or
    tensorrt-edge-llm's CUTLASS plugin; a per-channel-weight +
    dynamic-per-token-activation checkpoint builds and runs correctly but
    TRT's dense-FC fusion pass does not recognize that scale scheme and
    silently falls back to dequantize-to-FP16 + plain FP16 GEMM.

    Weight quantization needs no calibration -- `scale = max(abs(weight)) /
    448` is a pure function of the weight tensor itself -- so it happens here
    on the fly, one projection at a time (bounded peak memory: `readers`
    already does lazy per-tensor reads via safetensors, and each BF16
    projection tensor is a few hundred MB, not the whole ~54GB model).

    Activation `input_scale`, by contrast, genuinely requires observing real
    activation values from a forward pass -- that was calibrated once,
    offline, against this same checkpoint (real bfloat16 execution via plain
    `transformers.AutoModelForCausalLM`, forward hooks on gate/up/down,
    amax over a representative prompt set) and is read here from the small
    JSON file bundled with this family (`_FP8_ACTIVATION_SCALES_FILENAME`),
    not recomputed -- that is the one part of this whole scheme that is not
    cheap to redo on every build.

    The bundled scales are hand-collected rather than produced by Model
    Optimizer. That looks like a gap, so it was measured; the summary below is
    so nobody repeats the experiment expecting a different answer.

    Model Optimizer produces the same statistic. Running
    `mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)` over the same 64
    prompts and reading `input_quantizer._amax / 448` reproduces the bundled
    file almost exactly: 349 of 416 entries bit-identical, mean relative
    difference 0.2%. Its activation calibration is plain max, which is what
    the forward hooks already compute.

    More calibration data made accuracy worse, not better. Recalibrating on
    2048 real chat conversations (nvidia/Nemotron-Post-Training-Dataset-v2,
    rendered through the chat template) raised 384 of 416 scales, one by
    10.5x. Measured as perplexity over 1024 held-out conversations from the
    same corpus, with weights and everything else held fixed (PyTorch
    fake-quantisation, not an engine build, so the absolute values are only
    meaningful relative to each other):

        bf16                    51.77
        bundled scales          50.76   (-2.0% vs bf16)
        2048-sample recalib     56.15   (+8.5% vs bf16)

    The cause is the estimator, not the corpus. e4m3 is floating point, so a
    larger scale buys no precision -- it only trades clipping for underflow.
    Instrumenting 1.7e11 activation values showed the recalibrated scales
    removed clipping (0.00024% -> 0) but doubled underflow (0.45% -> 0.93%)
    at identical mean relative error. A single outlier in 2048 samples is
    enough to inflate one projection's amax and flush that projection's
    normal-range values to zero.

    The robust estimators Model Optimizer ships do not apply here.
    `MseCalibConfig` and `LocalHessianCalibConfig` both calibrate weights only
    ("input quantizers untouched"), and Local-Hessian is NVFP4-only.
    Percentile and entropy calibration exist as `HistogramCalibrator`, but
    nothing in the public calibration path passes the `method` argument
    `compute_amax()` requires, so they cannot be driven for activations in
    0.46.1.

    So: max calibration on a modest prompt set is what this format supports,
    and the bundled file is the best-measured version of it. Revisit if a
    newer Model Optimizer exposes percentile or entropy calibration for
    activations.

    Sets `disable_dual_gemm_fusion=True` on the returned context so
    `engine_builder.py` disables TRT's dual-GEMM auto-fusion at build
    time (see `_FP8_SELF_QUANTIZED_MLP_PROJECTIONS`'s comment above for why).
    """
    if readers is None:
        readers = _open_safetensors(Path(model_dir))
    num_layers = int(config.num_hidden_layers)
    num_heads = int(config.num_attention_heads)
    head_dim = int(config.head_dim)

    scales_path = Path(__file__).parent / _FP8_ACTIVATION_SCALES_FILENAME
    try:
        activation_scales = json.loads(scales_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Qwen3.8 FP8 self-quantization requires {scales_path} (one-time "
            "calibrated activation scales); it was not found next to "
            "quantization.py"
        ) from error

    scales: dict[str, _LayerScales] = {}

    def self_quantize_simple(layer: int, hf_stem: str, weight_stem: str) -> None:
        name = f"layer.{layer}.{weight_stem}"
        input_scale = activation_scales.get(name)
        if input_scale is None:
            return
        hf_prefix = f"model.language_model.layers.{layer}.{hf_stem}"
        weight_key = f"{hf_prefix}.weight"
        if not _has_tensor(readers, weight_key):
            return
        raw = _to_numpy_fp32(_get_raw_tensor(readers, weight_key))
        out_features, in_features = raw.shape
        packed, weight_scale = _quantize_fp8_weight(raw)
        weight = _FP8Weight(
            packed=packed, weight_scale=weight_scale,
            out_features=out_features, in_features=in_features)
        scales[name] = _LayerScales(input_scale=float(input_scale), weight=weight)

    for layer in range(num_layers):
        for hf_stem, weight_stem in _FP8_SELF_QUANTIZED_MLP_PROJECTIONS:
            self_quantize_simple(layer, hf_stem, weight_stem)

        for hf_stem, weight_stem in _FP8_ATTENTION_SIMPLE_PROJECTIONS:
            self_quantize_simple(layer, hf_stem, weight_stem)

        for hf_stem, weight_stem in _FP8_DELTANET_PROJECTIONS:
            self_quantize_simple(layer, hf_stem, weight_stem)

        # --- attention q_proj: split into (w_q, w_gate_attn), sharing one
        # calibrated input_scale and one self-quantized weight_scale ---
        q_input_scale = activation_scales.get(f"layer.{layer}.w_q")
        q_hf_prefix = f"model.language_model.layers.{layer}.self_attn.q_proj"
        q_weight_key = f"{q_hf_prefix}.weight"
        if q_input_scale is not None and _has_tensor(readers, q_weight_key):
            raw = _to_numpy_fp32(_get_raw_tensor(readers, q_weight_key))
            q_weight, gate_weight = _quantize_fp8_weight_split_q(raw, num_heads, head_dim)
            scales[f"layer.{layer}.w_q"] = _LayerScales(
                input_scale=float(q_input_scale), weight=q_weight)
            scales[f"layer.{layer}.w_gate_attn"] = _LayerScales(
                input_scale=float(q_input_scale), weight=gate_weight)

    if not scales:
        raise RuntimeError(
            "Qwen3.8 FP8 self-quantization found no matching MLP tensors in "
            "the checkpoint; is this the original Qwen/Qwen3.8-27B checkpoint?"
        )

    return Qwen38QuantContext(
        profile=_Profile(scales),
        graph_ops=graph_ops,
        disable_dual_gemm_fusion=True,
    )


def calibrate_qwen3_8_nvfp4(
    model_dir: Path, config, graph_ops, *, readers=None,
) -> Qwen38QuantContext:
    """Build the mixed or uniform NVFP4 Q/DQ context from the checkpoint's own quantized
    weights and calibrated activation scales.

    This checkpoint already ships a fully calibrated ModelOpt MIXED_PRECISION
    export (real packed weights + real activation scales for both schemes),
    so no forward-pass recalibration is needed -- just read the tensors
    straight from the safetensors files.

    `readers` may be a pre-opened `_ReaderCollection` (shared with
    `Qwen38Model.load_weights()` to avoid indexing the checkpoint's shards
    twice); if omitted, one is opened here.
    """
    if readers is None:
        readers = _open_safetensors(Path(model_dir))
    num_layers = int(config.num_hidden_layers)
    hidden = int(config.hidden_size)
    mlp_size = int(config.intermediate_size)
    vocab = int(config.vocab_size)
    num_heads = int(config.num_attention_heads)
    head_dim = int(config.head_dim)

    nvfp4_dims = {
        "w_gate": (mlp_size, hidden),
        "w_up": (mlp_size, hidden),
        "w_down": (hidden, mlp_size),
    }

    scales: dict[str, _LayerScales] = {}

    for layer in range(num_layers):
        # --- NVFP4: MLP (gate/up/down) ---
        for hf_stem, weight_stem in _NVFP4_MLP_PROJECTIONS:
            hf_prefix = f"model.language_model.layers.{layer}.{hf_stem}"
            input_scale = _read_input_scale(readers, hf_prefix)
            if input_scale is None:
                continue
            out_features, in_features = nvfp4_dims[weight_stem]
            weight = _read_nvfp4_weight(readers, hf_prefix, out_features, in_features)
            if weight is None:
                continue
            scales[f"layer.{layer}.{weight_stem}"] = _LayerScales(
                input_scale=input_scale, weight=weight)

        # Mixed exports use FP8 here; uniform exports retain NVFP4 here too.
        for hf_stem, weight_stem in _FP8_DELTANET_PROJECTIONS:
            hf_prefix = f"model.language_model.layers.{layer}.{hf_stem}"
            input_scale = _read_input_scale(readers, hf_prefix)
            if input_scale is None:
                continue
            weight = _read_prepared_weight(readers, hf_prefix)
            if weight is None:
                continue
            scales[f"layer.{layer}.{weight_stem}"] = _LayerScales(
                input_scale=input_scale, weight=weight)

        # Split quantized Q/gate rows while retaining their original scales.
        q_hf_prefix = f"model.language_model.layers.{layer}.self_attn.q_proj"
        q_input_scale = _read_input_scale(readers, q_hf_prefix)
        if q_input_scale is not None:
            q_weight, gate_weight = _read_prepared_weight_split_q(
                readers, q_hf_prefix, num_heads, head_dim)
            if q_weight is not None:
                scales[f"layer.{layer}.w_q"] = _LayerScales(
                    input_scale=q_input_scale, weight=q_weight)
                scales[f"layer.{layer}.w_gate_attn"] = _LayerScales(
                    input_scale=q_input_scale, weight=gate_weight)

        # Attention may likewise be FP8 (mixed) or NVFP4 (uniform).
        for hf_stem, weight_stem in _FP8_ATTENTION_SIMPLE_PROJECTIONS:
            hf_prefix = f"model.language_model.layers.{layer}.{hf_stem}"
            input_scale = _read_input_scale(readers, hf_prefix)
            if input_scale is None:
                continue
            weight = _read_prepared_weight(readers, hf_prefix)
            if weight is None:
                continue
            scales[f"layer.{layer}.{weight_stem}"] = _LayerScales(
                input_scale=input_scale, weight=weight)

    # --- NVFP4: lm_head ---
    lm_head_scale = _read_input_scale(readers, _NVFP4_LM_HEAD_HF_NAME)
    if lm_head_scale is not None:
        lm_head_weight = _read_nvfp4_weight(readers, _NVFP4_LM_HEAD_HF_NAME, vocab, hidden)
        if lm_head_weight is not None:
            scales[_NVFP4_LM_HEAD_WEIGHT_NAME] = _LayerScales(
                input_scale=lm_head_scale, weight=lm_head_weight)

    # Official uniform preparation may quantize the embedded draft as well.
    # Reuse its own packed weights and activation scales, never the target's.
    mtp_projections = [("mtp.fc", "fc")]
    mtp_projections.extend(
        (f"mtp.layers.0.{stem}", name)
        for stem, name in (*_NVFP4_MLP_PROJECTIONS, *_FP8_ATTENTION_SIMPLE_PROJECTIONS)
    )
    for hf_prefix, name in mtp_projections:
        input_scale = _read_input_scale(readers, hf_prefix)
        if input_scale is not None:
            weight = _read_prepared_weight(readers, hf_prefix)
            if weight is None:
                raise ValueError(f"{hf_prefix}: activation scale has no packed weight")
            scales[f"mtp_layer.{name}"] = _LayerScales(input_scale=input_scale, weight=weight)
    q_prefix = "mtp.layers.0.self_attn.q_proj"
    input_scale = _read_input_scale(readers, q_prefix)
    if input_scale is not None:
        query, gate = _read_prepared_weight_split_q(readers, q_prefix, num_heads, head_dim)
        if query is None:
            raise ValueError(f"{q_prefix}: activation scale has no packed weight")
        scales["mtp_layer.w_q"] = _LayerScales(input_scale=input_scale, weight=query)
        scales["mtp_layer.w_gate_attn"] = _LayerScales(input_scale=input_scale, weight=gate)

    if not scales:
        raise RuntimeError(
            "Qwen3.8 quantization calibration found no quantized tensors in "
            "the checkpoint; is this an nvidia/Qwen3.8-27B-NVFP4-style "
            "checkpoint?"
        )

    return Qwen38QuantContext(
        profile=_Profile(scales),
        graph_ops=graph_ops,
    )


def load_qwen3_8_group_int4(model_dir: Path, config, graph_ops, *, readers=None, compressed=False) -> Qwen38QuantContext:
    """Map each prepared projection once; preserve unquantized exclusions and original scales."""
    read_weight = _read_compressed_int4 if compressed else _read_awq_weight
    consumed = set()
    if readers is None:
        readers = _open_safetensors(Path(model_dir))
    scales = {}
    simple = (*_NVFP4_MLP_PROJECTIONS, *_FP8_ATTENTION_SIMPLE_PROJECTIONS,
              *_FP8_DELTANET_PROJECTIONS,
              ("linear_attn.in_proj_a", "deltanet_a_proj"),
              ("linear_attn.in_proj_b", "deltanet_b_proj"))

    def add(hf_prefix, name):
        weight = read_weight(readers, hf_prefix)
        if weight is not None:
            scales[name] = _LayerScales(None, weight)
            consumed.add(hf_prefix)

    def layer(hf_prefix, name):
        for source, target in simple:
            add(f"{hf_prefix}.{source}", f"{name}.{target}")
        query, gate = _read_prepared_weight_split_q(
            readers, f"{hf_prefix}.self_attn.q_proj", config.num_attention_heads,
            config.head_dim, read_weight=read_weight)
        if query is not None:
            consumed.add(f"{hf_prefix}.self_attn.q_proj")
            scales[f"{name}.w_q"] = _LayerScales(None, query)
            scales[f"{name}.w_gate_attn"] = _LayerScales(None, gate)

    for index in range(config.num_hidden_layers):
        layer(f"model.language_model.layers.{index}", f"layer.{index}")
    add("lm_head", "w_lm_head")
    add("mtp.fc", "mtp_layer.fc")
    layer("mtp.layers.0", "mtp_layer")
    if compressed:
        source = {key.removesuffix(".weight_packed") for key in readers.tensor_map if key.endswith(".weight_packed")}
        if source != consumed:
            raise ValueError("Native compressed INT4 contains unmapped packed projections")
    if not scales:
        raise ValueError("Native grouped INT4 requires prepared projection weights")
    return Qwen38QuantContext(profile=_Profile(scales), graph_ops=graph_ops)
