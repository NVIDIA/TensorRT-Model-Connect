# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and load LW-DETR safetensors checkpoints."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .checkpoint import ModelConfig


def batch_norm_affine(gamma, beta, mean, variance, eps: float):
    if np.any(variance < 0):
        raise ValueError("LW-DETR batch normalization variance must be nonnegative")
    if not (
        np.isfinite(gamma).all()
        and np.isfinite(beta).all()
        and np.isfinite(mean).all()
        and np.isfinite(variance).all()
    ):
        raise ValueError("LW-DETR batch normalization parameters must be finite")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denom = np.sqrt(variance.astype(np.float64) + float(eps))
        scale = (gamma.astype(np.float64) / denom).astype(np.float32)
        shift = (beta.astype(np.float64) - mean.astype(np.float64) * scale.astype(np.float64)).astype(
            np.float32
        )
    if not np.isfinite(scale).all() or not np.isfinite(shift).all():
        raise ValueError("LW-DETR batch normalization exceeds the float32 range")
    return scale, shift


def _cubic_weights(offsets: np.ndarray) -> np.ndarray:
    a = -0.75
    abs_t = np.abs(offsets)
    weights = np.zeros_like(abs_t, dtype=np.float64)
    inner = abs_t <= 1.0
    outer = (abs_t > 1.0) & (abs_t < 2.0)
    weights[inner] = ((a + 2.0) * abs_t[inner] - (a + 3.0)) * abs_t[inner] * abs_t[inner] + 1.0
    weights[outer] = (
        ((a * abs_t[outer] - 5.0 * a) * abs_t[outer] + 8.0 * a) * abs_t[outer] - 4.0 * a
    )
    return weights


def _bicubic_1d_matrix(in_size: int, out_size: int) -> np.ndarray:
    scale = in_size / out_size
    coords = (np.arange(out_size, dtype=np.float64) + 0.5) * scale - 0.5
    base = np.floor(coords).astype(np.int64)
    taps = np.array([-1, 0, 1, 2], dtype=np.int64)
    indices = np.clip(base[:, None] + taps[None, :], 0, in_size - 1)
    weights = _cubic_weights(coords[:, None] - (base[:, None] + taps[None, :]))
    weights /= weights.sum(axis=1, keepdims=True)
    matrix = np.zeros((out_size, in_size), dtype=np.float64)
    rows = np.arange(out_size)
    for col in range(4):
        np.add.at(matrix, (rows, indices[:, col]), weights[:, col])
    return matrix


def interpolate_position_embeddings(
    position_embeddings: np.ndarray, target_h: int, target_w: int
) -> np.ndarray:
    """Strip CLS token and bicubic-interpolate absolute position embeddings to (1, C, H, W)."""
    if position_embeddings.ndim != 3 or position_embeddings.shape[0] != 1:
        raise ValueError("LW-DETR position_embeddings must have shape (1, N, C)")
    spatial = position_embeddings[:, 1:, :]
    num_positions = spatial.shape[1]
    side = int(np.isqrt(num_positions)) if hasattr(np, "isqrt") else int(round(num_positions**0.5))
    if side * side != num_positions or side < 1:
        raise ValueError("LW-DETR absolute position embeddings must form a square grid")
    channels = spatial.shape[2]
    grid = np.transpose(spatial.reshape(1, side, side, channels), (0, 3, 1, 2))
    if side == target_h and side == target_w:
        return np.ascontiguousarray(grid, dtype=np.float32)
    mat_h = _bicubic_1d_matrix(side, target_h)
    mat_w = _bicubic_1d_matrix(side, target_w)
    tmp = np.einsum("ij,ncjk->ncik", mat_h, grid.astype(np.float64))
    out = np.einsum("kl,ncil->ncik", mat_w, tmp)
    result = np.ascontiguousarray(out, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Interpolated LW-DETR position embeddings are non-finite")
    return result


def tensor_shapes(config: ModelConfig) -> tuple[dict[str, tuple[int, ...]], set[str]]:
    """Return (required FP32 tensor shapes, optional I64 batch-norm counter keys)."""
    shapes: dict[str, tuple[int, ...]] = {}
    bn_counters: set[str] = set()
    bb = config.backbone
    d_model = config.d_model

    def vector_pair(prefix: str, width: int) -> None:
        shapes[f"{prefix}.weight"] = (width,)
        shapes[f"{prefix}.bias"] = (width,)

    def linear(prefix: str, src: int, dst: int, *, bias: bool = True) -> None:
        shapes[f"{prefix}.weight"] = (dst, src)
        if bias:
            shapes[f"{prefix}.bias"] = (dst,)

    def conv_norm(prefix: str, src: int, dst: int, kernel: int) -> None:
        shapes[f"{prefix}.conv.weight"] = (dst, src, kernel, kernel)
        vector_pair(f"{prefix}.norm", dst)
        shapes[f"{prefix}.norm.running_mean"] = (dst,)
        shapes[f"{prefix}.norm.running_var"] = (dst,)
        bn_counters.add(f"{prefix}.norm.num_batches_tracked")

    # Backbone embeddings
    emb = "model.backbone.backbone.embeddings"
    shapes[f"{emb}.projection.weight"] = (bb.hidden_size, bb.num_channels, bb.patch_size, bb.patch_size)
    shapes[f"{emb}.projection.bias"] = (bb.hidden_size,)
    if bb.use_absolute_position_embeddings:
        pre_patches = (bb.pretrain_image_size // bb.patch_size) ** 2
        shapes[f"{emb}.position_embeddings"] = (1, pre_patches + 1, bb.hidden_size)

    # Backbone ViT encoder
    for layer_idx in range(bb.num_hidden_layers):
        prefix = f"model.backbone.backbone.encoder.layer.{layer_idx}"
        attn = f"{prefix}.attention.attention"
        linear(f"{attn}.query", bb.hidden_size, bb.hidden_size, bias=bb.qkv_bias)
        linear(f"{attn}.key", bb.hidden_size, bb.hidden_size, bias=False)
        linear(f"{attn}.value", bb.hidden_size, bb.hidden_size, bias=bb.qkv_bias)
        linear(f"{prefix}.attention.output", bb.hidden_size, bb.hidden_size, bias=True)
        shapes[f"{prefix}.gamma_1"] = (bb.hidden_size,)
        shapes[f"{prefix}.gamma_2"] = (bb.hidden_size,)
        linear(f"{prefix}.intermediate.fc1", bb.hidden_size, bb.mlp_dim, bias=True)
        linear(f"{prefix}.intermediate.fc2", bb.mlp_dim, bb.hidden_size, bias=True)
        vector_pair(f"{prefix}.layernorm_before", bb.hidden_size)
        vector_pair(f"{prefix}.layernorm_after", bb.hidden_size)

    # Multi-scale projector
    c2f_hidden = config.c2f_hidden_channels
    num_out_feats = len(bb.out_indices)
    for scale_idx, scale in enumerate(config.projector_scale_factors):
        sp = f"model.backbone.projector.scale_layers.{scale_idx}"
        inter_dim = bb.hidden_size
        for feat_idx in range(num_out_feats):
            smp = f"{sp}.sampling_layers.{feat_idx}.layers"
            if scale == 2.0:
                if bb.hidden_size > 512:
                    conv_norm(f"{smp}.0", bb.hidden_size, bb.hidden_size // 2, 1)
                    shapes[f"{smp}.1.weight"] = (bb.hidden_size // 2, bb.hidden_size // 4, 2, 2)
                    shapes[f"{smp}.1.bias"] = (bb.hidden_size // 4,)
                else:
                    shapes[f"{smp}.0.weight"] = (bb.hidden_size, bb.hidden_size // 2, 2, 2)
                    shapes[f"{smp}.0.bias"] = (bb.hidden_size // 2,)
            elif scale == 0.5:
                conv_norm(f"{smp}.0", bb.hidden_size, bb.hidden_size, 3)
        if scale == 2.0:
            inter_dim = bb.hidden_size // 4 if bb.hidden_size > 512 else bb.hidden_size // 2
        proj_in = inter_dim * num_out_feats
        c2f = f"{sp}.projector_layer"
        conv_norm(f"{c2f}.conv1", proj_in, 2 * c2f_hidden, 1)
        for block_idx in range(config.c2f_num_blocks):
            conv_norm(f"{c2f}.bottlenecks.{block_idx}.conv1", c2f_hidden, c2f_hidden, 3)
            conv_norm(f"{c2f}.bottlenecks.{block_idx}.conv2", c2f_hidden, c2f_hidden, 3)
        conv_norm(f"{c2f}.conv2", (2 + config.c2f_num_blocks) * c2f_hidden, d_model, 1)
        vector_pair(f"{sp}.layer_norm", d_model)

    # Group-DETR encoder output proposal heads (all groups validated; group 0 used at inference)
    for group_idx in range(config.group_detr):
        linear(f"model.enc_output.{group_idx}", d_model, d_model)
        vector_pair(f"model.enc_output_norm.{group_idx}", d_model)
        linear(f"model.enc_out_class_embed.{group_idx}", d_model, config.num_classes)
        linear(f"model.enc_out_bbox_embed.{group_idx}.layers.0", d_model, d_model)
        linear(f"model.enc_out_bbox_embed.{group_idx}.layers.1", d_model, d_model)
        linear(f"model.enc_out_bbox_embed.{group_idx}.layers.2", d_model, 4)

    # Learned query features and reference point embeddings
    total_queries = config.num_queries * config.group_detr
    shapes["model.query_feat.weight"] = (total_queries, d_model)
    shapes["model.reference_point_embed.weight"] = (total_queries, 4)

    # Decoder
    linear("model.decoder.ref_point_head.layers.0", 2 * d_model, d_model)
    linear("model.decoder.ref_point_head.layers.1", d_model, d_model)
    vector_pair("model.decoder.layernorm", d_model)

    num_levels = len(config.projector_scale_factors)
    cross_heads = config.decoder_cross_attention_heads
    n_points = config.decoder_n_points
    for layer_idx in range(config.decoder_layers):
        dl = f"model.decoder.layers.{layer_idx}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            linear(f"{dl}.self_attn.{proj}", d_model, d_model, bias=config.attention_bias)
        vector_pair(f"{dl}.self_attn_layer_norm", d_model)
        linear(f"{dl}.cross_attn.sampling_offsets", d_model, cross_heads * num_levels * n_points * 2)
        linear(f"{dl}.cross_attn.attention_weights", d_model, cross_heads * num_levels * n_points)
        linear(f"{dl}.cross_attn.value_proj", d_model, d_model)
        linear(f"{dl}.cross_attn.output_proj", d_model, d_model)
        vector_pair(f"{dl}.cross_attn_layer_norm", d_model)
        linear(f"{dl}.mlp.fc1", d_model, config.decoder_ffn_dim)
        linear(f"{dl}.mlp.fc2", config.decoder_ffn_dim, d_model)
        vector_pair(f"{dl}.layer_norm", d_model)

    # Final detection heads
    linear("class_embed", d_model, config.num_classes)
    linear("bbox_embed.layers.0", d_model, d_model)
    linear("bbox_embed.layers.1", d_model, d_model)
    linear("bbox_embed.layers.2", d_model, 4)

    return shapes, bn_counters


def _is_inference_tensor(name: str) -> bool:
    for prefix in (
        "model.enc_output.",
        "model.enc_output_norm.",
        "model.enc_out_class_embed.",
        "model.enc_out_bbox_embed.",
    ):
        if name.startswith(prefix):
            group = name[len(prefix) :].split(".", 1)[0]
            return group == "0"
    return True


def _read_archive(archive, expected: dict[str, tuple[int, ...]], bn_counters: set[str]):
    present = set(archive.keys())
    missing = expected.keys() - present
    extra = present - expected.keys() - bn_counters
    if missing or extra:
        raise ValueError(
            f"LW-DETR checkpoint tensors differ: missing={sorted(missing)}, "
            f"unexpected={sorted(extra)}"
        )
    for name in bn_counters & present:
        tensor = archive.get_slice(name)
        if tensor.get_dtype() != "I64" or tuple(tensor.get_shape()) != ():
            raise ValueError(f"Expected scalar I64 tensor {name}")
    for name, shape in expected.items():
        tensor = archive.get_slice(name)
        if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
            raise ValueError(f"Expected FP32 tensor {name} with shape {shape}")
    weights = {}
    for name in expected:
        if not _is_inference_tensor(name):
            continue
        array = archive.get_tensor(name)
        if not np.isfinite(array).all():
            raise ValueError(f"LW-DETR tensor {name} contains non-finite values")
        weights[name] = array
    return weights


def load_weights(model_dir: Path, config: ModelConfig) -> dict[str, np.ndarray]:
    expected, bn_counters = tensor_shapes(config)
    with safe_open(model_dir / "model.safetensors", framework="np") as archive:
        return _read_archive(archive, expected, bn_counters)
