# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE Vision Transformer and PatchMerger strongly-typed TensorRT engine."""

from __future__ import annotations

import gc

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeVisionConfig
from .trt_ops import TrtGraph


def load_vision_weights(
    checkpoint: SafetensorsCheckpoint, config: Qwen4MoeVisionConfig
) -> dict[str, np.ndarray]:
    """Load and shape-validate all visual encoder tensors from the checkpoint."""
    prefix = "model.visual."
    h = config.hidden_size
    inter = config.intermediate_size
    merged_h = h * config.merge_unit
    weights: dict[str, np.ndarray] = {}

    proj = checkpoint.bf16(
        prefix + "patch_embed.proj.weight",
        (h, config.in_channels, config.temporal_patch_size, config.patch_size, config.patch_size),
    )
    weights["patch_embed.proj.weight"] = np.ascontiguousarray(proj.reshape(h, config.patch_width))
    weights["patch_embed.proj.bias"] = checkpoint.bf16(prefix + "patch_embed.proj.bias", (h,), fp32=True)
    weights["pos_embed.weight"] = checkpoint.bf16(
        prefix + "pos_embed.weight", (config.num_position_embeddings, h)
    )

    for i in range(config.depth):
        bp = f"blocks.{i}."
        weights[bp + "norm1.weight"] = checkpoint.bf16(prefix + bp + "norm1.weight", (h,), fp32=True)
        weights[bp + "norm1.bias"] = checkpoint.bf16(prefix + bp + "norm1.bias", (h,), fp32=True)
        weights[bp + "norm2.weight"] = checkpoint.bf16(prefix + bp + "norm2.weight", (h,), fp32=True)
        weights[bp + "norm2.bias"] = checkpoint.bf16(prefix + bp + "norm2.bias", (h,), fp32=True)
        weights[bp + "attn.qkv.weight"] = checkpoint.bf16(prefix + bp + "attn.qkv.weight", (3 * h, h))
        weights[bp + "attn.qkv.bias"] = checkpoint.bf16(prefix + bp + "attn.qkv.bias", (3 * h,), fp32=True)
        weights[bp + "attn.proj.weight"] = checkpoint.bf16(prefix + bp + "attn.proj.weight", (h, h))
        weights[bp + "attn.proj.bias"] = checkpoint.bf16(prefix + bp + "attn.proj.bias", (h,), fp32=True)
        weights[bp + "mlp.linear_fc1.weight"] = checkpoint.bf16(
            prefix + bp + "mlp.linear_fc1.weight", (inter, h)
        )
        weights[bp + "mlp.linear_fc1.bias"] = checkpoint.bf16(
            prefix + bp + "mlp.linear_fc1.bias", (inter,), fp32=True
        )
        weights[bp + "mlp.linear_fc2.weight"] = checkpoint.bf16(
            prefix + bp + "mlp.linear_fc2.weight", (h, inter)
        )
        weights[bp + "mlp.linear_fc2.bias"] = checkpoint.bf16(
            prefix + bp + "mlp.linear_fc2.bias", (h,), fp32=True
        )

    weights["merger.norm.weight"] = checkpoint.bf16(prefix + "merger.norm.weight", (h,), fp32=True)
    weights["merger.norm.bias"] = checkpoint.bf16(prefix + "merger.norm.bias", (h,), fp32=True)
    weights["merger.linear_fc1.weight"] = checkpoint.bf16(
        prefix + "merger.linear_fc1.weight", (merged_h, merged_h)
    )
    weights["merger.linear_fc1.bias"] = checkpoint.bf16(
        prefix + "merger.linear_fc1.bias", (merged_h,), fp32=True
    )
    weights["merger.linear_fc2.weight"] = checkpoint.bf16(
        prefix + "merger.linear_fc2.weight", (config.out_hidden_size, merged_h)
    )
    weights["merger.linear_fc2.bias"] = checkpoint.bf16(
        prefix + "merger.linear_fc2.bias", (config.out_hidden_size,), fp32=True
    )
    return weights


def apply_vision_gelu(g: TrtGraph, x: trt.ITensor, *, approximate: bool) -> trt.ITensor:
    """Apply FP32 GELU (exact ERF or tanh approximation) before rounding back to BF16."""
    import tensorrt as trt

    kind = trt.ActivationType.GELU_TANH if approximate else trt.ActivationType.GELU_ERF
    return g.cast(g.n.add_activation(g.cast(x, trt.float32), kind).get_output(0), trt.bfloat16)


def build_vision_engine(
    config: Qwen4MoeVisionConfig,
    weights: dict[str, np.ndarray],
    max_patches: int,
    *,
    verbose: bool = False,
) -> bytes:
    """Build the strongly-typed BF16 TensorRT engine for one visual frame/temporal group."""
    unit = config.merge_unit
    if max_patches < unit or max_patches % unit != 0:
        raise ValueError(f"max_patches ({max_patches}) must be a positive multiple of {unit}")

    h = config.hidden_size
    heads = config.num_heads
    dim = config.head_dim
    half_dim = dim // 2

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_cfg = builder.create_builder_config()
    build_cfg.builder_optimization_level = 3
    build_cfg.clear_flag(trt.BuilderFlag.TF32)

    patches = network.add_input("patches", trt.bfloat16, (-1, config.patch_width))
    angles = network.add_input("rotary_angles", trt.float32, (-1, half_dim))
    indices = network.add_input("position_indices", trt.int32, (4, -1))
    factors = network.add_input("position_weights", trt.float32, (4, -1))
    patches.set_dimension_name(0, "patch_count")
    angles.set_dimension_name(0, "patch_count")
    indices.set_dimension_name(1, "patch_count")
    factors.set_dimension_name(1, "patch_count")

    profile = builder.create_optimization_profile()
    optimum = min(max_patches, max(unit, 256 - (256 % unit)))
    profile.set_shape("patches", (unit, config.patch_width), (optimum, config.patch_width), (max_patches, config.patch_width))
    profile.set_shape("rotary_angles", (unit, half_dim), (optimum, half_dim), (max_patches, half_dim))
    profile.set_shape("position_indices", (4, unit), (4, optimum), (4, max_patches))
    profile.set_shape("position_weights", (4, unit), (4, optimum), (4, max_patches))
    build_cfg.add_optimization_profile(profile)

    g = TrtGraph(network)

    def _gelu(x: trt.ITensor, *, approximate: bool) -> trt.ITensor:
        return apply_vision_gelu(g, x, approximate=approximate)

    hidden = g.linear(
        patches,
        weights["patch_embed.proj.weight"],
        bias=weights["patch_embed.proj.bias"],
        out_dtype=trt.bfloat16,
        fp32_accum=True,
    )
    pos_table = g.const(weights["pos_embed.weight"])
    embedded_pos = g.gather(pos_table, indices, 0)
    weighted_pos = g.mul(g.cast(embedded_pos, trt.float32), g.reshape(factors, (4, -1, 1)))
    position = g.cast(
        network.add_reduce(weighted_pos, trt.ReduceOperation.SUM, 1, keep_dims=False).get_output(0),
        trt.bfloat16,
    )
    hidden = g.cast(g.add(g.cast(hidden, trt.float32), g.cast(position, trt.float32)), trt.bfloat16)

    phase = g.concat([angles, angles], axis=1)
    cosine = g.reshape(g.unary(phase, trt.UnaryOperation.COS), (-1, 1, dim))
    sine = g.reshape(g.unary(phase, trt.UnaryOperation.SIN), (-1, 1, dim))

    def _rotate(x: trt.ITensor) -> trt.ITensor:
        fp = g.cast(x, trt.float32)
        halves = g.reshape(fp, (-1, heads, 2, half_dim))
        a = g.gather(halves, g.const(np.array([0], dtype=np.int32)), 2)
        b = g.gather(halves, g.const(np.array([1], dtype=np.int32)), 2)
        rotated = g.reshape(g.concat([g.unary(b, trt.UnaryOperation.NEG), a], axis=2), (-1, heads, dim))
        return g.cast(g.add(g.mul(fp, cosine), g.mul(rotated, sine)), trt.bfloat16)

    approx_block_gelu = config.hidden_act != "gelu"
    for i in range(config.depth):
        bp = f"blocks.{i}."
        norm1 = g.layer_norm(hidden, weights[bp + "norm1.weight"], weights[bp + "norm1.bias"])
        qkv = g.reshape(
            g.linear(
                norm1,
                weights[bp + "attn.qkv.weight"],
                bias=weights[bp + "attn.qkv.bias"],
                out_dtype=trt.bfloat16,
                fp32_accum=True,
            ),
            (-1, 3, heads, dim),
        )
        q, k, v = [
            g.reshape(g.gather(qkv, g.const(np.array([part], dtype=np.int32)), 1), (-1, heads, dim))
            for part in range(3)
        ]
        q = g.permute(g.cast(_rotate(q), trt.float32), (1, 0, 2))
        k = g.permute(g.cast(_rotate(k), trt.float32), (1, 0, 2))
        v = g.permute(g.cast(v, trt.float32), (1, 0, 2))

        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = g.mul(scores, g.scalar(dim**-0.5, 3, np.float32))
        sm = network.add_softmax(scores)
        sm.axes = 1 << 2
        attn = network.add_matrix_multiply(
            sm.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        attn_bf16 = g.cast(g.reshape(g.permute(attn, (1, 0, 2)), (-1, h)), trt.bfloat16)
        proj_out = g.linear(
            attn_bf16,
            weights[bp + "attn.proj.weight"],
            bias=weights[bp + "attn.proj.bias"],
            out_dtype=trt.float32,
            fp32_accum=True,
        )
        hidden = g.cast(g.add(g.cast(hidden, trt.float32), proj_out), trt.bfloat16)

        norm2 = g.layer_norm(hidden, weights[bp + "norm2.weight"], weights[bp + "norm2.bias"])
        fc1 = g.linear(
            norm2,
            weights[bp + "mlp.linear_fc1.weight"],
            bias=weights[bp + "mlp.linear_fc1.bias"],
            out_dtype=trt.float32,
            fp32_accum=True,
        )
        fc1 = _gelu(fc1, approximate=approx_block_gelu)
        fc2 = g.linear(
            fc1,
            weights[bp + "mlp.linear_fc2.weight"],
            bias=weights[bp + "mlp.linear_fc2.bias"],
            out_dtype=trt.float32,
            fp32_accum=True,
        )
        hidden = g.cast(g.add(g.cast(hidden, trt.float32), fc2), trt.bfloat16)

    merged_norm = g.layer_norm(hidden, weights["merger.norm.weight"], weights["merger.norm.bias"])
    merged = g.reshape(merged_norm, (-1, h * unit))
    merged = g.linear(
        merged,
        weights["merger.linear_fc1.weight"],
        bias=weights["merger.linear_fc1.bias"],
        out_dtype=trt.float32,
        fp32_accum=True,
    )
    # PatchMerger always uses exact nn.GELU independent of block hidden_act.
    merged = _gelu(merged, approximate=False)
    result = g.linear(
        merged,
        weights["merger.linear_fc2.weight"],
        bias=weights["merger.linear_fc2.bias"],
        out_dtype=trt.bfloat16,
        fp32_accum=True,
    )
    result.name = "visual_features"
    network.mark_output(result)

    plan = builder.build_serialized_network(network, build_cfg)
    if plan is None:
        raise RuntimeError("Qwen4-MoE visual TensorRT engine build failed")
    data = bytes(plan)
    del plan
    gc.collect()
    return data
