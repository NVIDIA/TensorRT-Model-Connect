# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native single-device TensorRT Omni-DiT for MiniMax-H3."""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path

import numpy as np

import tensorrt as trt
from . import trt_compat

from . import rtx_graph_ops as op
from .rtx_config import (
    DENOISER_DEFAULT_WORKSPACE_BYTES,
    MiniMaxH3Config,
    SOL_ENGINE_1344X768_124F,
)


def _dense_modality_change(
    network, delta_abs, previous_abs, reference, *, trailing_reference=None, target_mask=None
):
    # Magnitudes come from the existing BF16 subtraction, then FP32 cast.
    # Reuse them so the global metric and modality guards share rounding.
    current = op.slice_rows_like_from_end(
        network, delta_abs, reference, trailing_reference=trailing_reference
    )
    previous = op.slice_rows_like_from_end(
        network, previous_abs, reference, trailing_reference=trailing_reference
    )
    if target_mask is not None:
        zero = op.constant(network, np.zeros((1, 1), dtype=np.float32))
        current = network.add_select(target_mask, current, zero).get_output(0)
        previous = network.add_select(target_mask, previous, zero).get_output(0)
    numerator = network.add_reduce(current, trt.ReduceOperation.SUM, 3, True).get_output(0)
    denominator = network.add_reduce(previous, trt.ReduceOperation.SUM, 3, True).get_output(0)
    epsilon = op.constant(network, np.full((1, 1), 1.0e-8, dtype=np.float32))
    denominator = network.add_elementwise(
        denominator, epsilon, trt.ElementWiseOperation.MAX
    ).get_output(0)
    return network.add_elementwise(numerator, denominator, trt.ElementWiseOperation.DIV).get_output(
        0
    )


def _guard_dense_cache_metric(
    network, global_metric, delta_abs, previous_abs, video, audio, adaln_indices
):
    # Partition before masking: FL2VA vision/text tokens can also use index 0.
    # Only video rows with target clock/modality index 0 enter this guard;
    # condition-video rows use index 6 and remain in the unchanged global gate.
    indices = network.add_shuffle(adaln_indices)
    indices.reshape_dims = (-1, 1)
    video_indices = op.slice_rows_like_from_end(network, indices.get_output(0), video)
    target = network.add_elementwise(
        video_indices,
        op.constant(network, np.zeros((1, 1), dtype=np.int32), dtype=np.int32),
        trt.ElementWiseOperation.EQUAL,
    ).get_output(0)
    video_change = _dense_modality_change(
        network, delta_abs, previous_abs, video, target_mask=target
    )
    audio_change = _dense_modality_change(
        network, delta_abs, previous_abs, audio, trailing_reference=video
    )
    metric = global_metric
    invalid = None
    for change in (global_metric, video_change, audio_change):
        metric = network.add_elementwise(metric, change, trt.ElementWiseOperation.MAX).get_output(0)
        # MAX is not required to preserve NaNs. Do not let any operand hide an
        # invalid gate; the existing runtime treats infinity as a full refresh.
        is_nan = network.add_unary(change, trt.UnaryOperation.ISNAN).get_output(0)
        is_inf = network.add_unary(change, trt.UnaryOperation.ISINF).get_output(0)
        bad = network.add_elementwise(is_nan, is_inf, trt.ElementWiseOperation.OR).get_output(0)
        invalid = (
            bad
            if invalid is None
            else network.add_elementwise(invalid, bad, trt.ElementWiseOperation.OR).get_output(0)
        )
    infinity = op.constant(network, np.full((1, 1), np.inf, dtype=np.float32))
    return network.add_select(invalid, infinity, metric).get_output(0)


def _refiner_checkpoint_keys(profile: MiniMaxH3Config) -> tuple[str, ...]:
    names: list[str] = []
    for index in range(profile.num_refiner_layers):
        prefix = f"token_refiner.refiner_blocks.{index}"
        names.extend(
            [
                f"{prefix}.norm1.weight",
                f"{prefix}.norm2.weight",
                *(f"{prefix}.attn.to_{name}.weight" for name in ("q", "k", "v")),
                f"{prefix}.attn.norm_q.weight",
                f"{prefix}.attn.norm_k.weight",
                f"{prefix}.attn.to_out.0.weight",
                f"{prefix}.ff.net.0.proj.weight",
                f"{prefix}.ff.net.2.weight",
            ]
        )
    return tuple(names)


def _block_checkpoint_keys(indices) -> tuple[str, ...]:
    names: list[str] = []
    for index in indices:
        prefix = f"transformer_blocks.{index}"
        names.extend(
            [
                f"{prefix}.norm1.weight",
                f"{prefix}.norm2.weight",
                *(f"{prefix}.attn.to_{name}.weight" for name in ("q", "k", "v")),
                f"{prefix}.attn.norm_q.weight",
                f"{prefix}.attn.norm_k.weight",
                f"{prefix}.attn.to_out.0.weight",
                f"{prefix}.ff.net.0.proj.weight",
                f"{prefix}.ff.net.2.weight",
            ]
        )
    return tuple(names)


def head_checkpoint_keys(
    profile: MiniMaxH3Config = SOL_ENGINE_1344X768_124F,
) -> tuple[str, ...]:
    """Weights used by packing, token refinement, and transformer block zero."""

    return (
        "proj_in.weight",
        "proj_in.bias",
        "audio_proj_in.weight",
        "audio_proj_in.bias",
        "context_embedder.weight",
        "context_embedder.bias",
        "token_refiner.final_norm.weight",
        *_refiner_checkpoint_keys(profile),
        *_block_checkpoint_keys(range(1)),
    )


def _tail_block_range(profile: MiniMaxH3Config, start: int, end: int | None) -> range:
    end = profile.num_layers if end is None else end
    if any(not isinstance(value, int) or isinstance(value, bool) for value in (start, end)):
        raise ValueError("MiniMax-H3 tail block bounds must be integers")
    if not 1 <= start < end <= profile.num_layers:
        raise ValueError("MiniMax-H3 tail block range is invalid")
    if not profile.turbo and (start != 1 or end != profile.num_layers):
        raise ValueError("MiniMax-H3 partitioned tails require Turbo")
    return range(start, end)


def tail_checkpoint_keys(
    profile: MiniMaxH3Config = SOL_ENGINE_1344X768_124F,
    *,
    block_start: int = 1,
    block_end: int | None = None,
) -> tuple[str, ...]:
    """Weights used by transformer blocks one through the final block."""

    return _block_checkpoint_keys(_tail_block_range(profile, block_start, block_end))


def finish_checkpoint_keys() -> tuple[str, ...]:
    """Weights used by the final norm and modality-specific projections."""

    return (
        "norm_out.norm.weight",
        "proj_out.weight",
        "proj_out.bias",
        "audio_proj_out.weight",
        "audio_proj_out.bias",
    )


def checkpoint_keys(
    profile: MiniMaxH3Config = SOL_ENGINE_1344X768_124F,
) -> tuple[str, ...]:
    """Checkpoint tensors used by all DiT plans, excluding AdaLN."""

    return (
        *head_checkpoint_keys(profile),
        *tail_checkpoint_keys(profile),
        *finish_checkpoint_keys(),
    )


def _slice_modulation(network, selected, index: int, width: int):
    value = op.dynamic_slice(network, selected, (0, index, 0), (None, 1, width))
    reshape = network.add_shuffle(value)
    reshape.reshape_dims = (-1, width)
    return reshape.get_output(0)


def _per_head_norm(network, tensor, weight, profile: MiniMaxH3Config, rows: int):
    reshape = network.add_shuffle(tensor)
    reshape.reshape_dims = (-1, profile.num_heads, profile.head_dim)
    value = reshape.get_output(0)
    # The Turbo author's CUDA autocast RMSNorm returns FP32. Keep that result
    # through rotate-half, then round Q/K to the SDPA input dtype.
    if profile.fp32_residual:
        value = op.cast(network, value, trt.float32)
    normalized = op.rms_norm(network, value, weight, profile.head_dim, profile.norm_eps)
    flatten = network.add_shuffle(normalized)
    flatten.reshape_dims = (rows, profile.attention_size)
    return flatten.get_output(0)


def _rope_tables(network, position_ids, profile: MiniMaxH3Config):
    positions = op.cast(network, position_ids, trt.float32)
    position_shape = network.add_shuffle(positions)
    position_shape.reshape_dims = (-1, 3, 1)
    inverse = 1.0 / (
        10000.0
        ** (
            np.arange(0, 2 * profile.rope_freq_dim, 2, dtype=np.float32)
            / (2 * profile.rope_freq_dim)
        )
    )
    inverse = op.constant(network, inverse.reshape(1, 1, profile.rope_freq_dim))
    frequency = network.add_elementwise(
        position_shape.get_output(0), inverse, trt.ElementWiseOperation.PROD
    ).get_output(0)
    flatten = network.add_shuffle(frequency)
    flatten.reshape_dims = (1, -1, 3 * profile.rope_freq_dim)
    cos = network.add_unary(flatten.get_output(0), trt.UnaryOperation.COS).get_output(0)
    sin = network.add_unary(flatten.get_output(0), trt.UnaryOperation.SIN).get_output(0)
    return cos, sin


def _native_attention(network, q, k, v, *, rows: int, profile: MiniMaxH3Config, name: str):
    q4 = op.rows_to_heads(network, q, profile.num_heads, profile.head_dim)
    k4 = op.rows_to_heads(network, k, profile.num_heads, profile.head_dim)
    v4 = op.rows_to_heads(network, v, profile.num_heads, profile.head_dim)
    scale = op.constant(
        network,
        np.full((1, 1, 1, 1), 1.0 / math.sqrt(profile.head_dim), dtype=np.float32),
    )
    scale = op.cast(network, scale, q4.dtype)
    q4 = network.add_elementwise(q4, scale, trt.ElementWiseOperation.PROD).get_output(0)
    attention = network.add_attention(q4, k4, v4, trt.AttentionNormalizationOp.SOFTMAX, False)
    if attention is None:
        raise RuntimeError("TensorRT failed to add MiniMax-H3 token-refiner attention")
    attention.name = name
    attention.metadata = f"trtmc.native_op=IAttention;source={name}"
    attention.get_output(0).name = f"{name}.output"
    attention.decomposable = False
    return op.heads_to_rows(network, attention.get_output(0), profile.attention_size)


def _attention_block(
    network,
    hidden,
    weights,
    prefix: str,
    profile: MiniMaxH3Config,
    rows: int,
    *,
    cos=None,
    sin=None,
    consume_weights: bool = False,
):
    q, k, v = op.fused_qkv(
        network,
        hidden,
        weights,
        f"{prefix}.attn",
        consume_weights=consume_weights,
    )
    q = _per_head_norm(network, q, weights[f"{prefix}.attn.norm_q.weight"], profile, rows)
    k = _per_head_norm(network, k, weights[f"{prefix}.attn.norm_k.weight"], profile, rows)
    if cos is not None:
        rotary_dim = 6 * profile.rope_freq_dim
        q = op.partial_rope(
            network,
            q,
            cos,
            sin,
            heads=profile.num_heads,
            head_dim=profile.head_dim,
            rotary_dim=rotary_dim,
        )
        k = op.partial_rope(
            network,
            k,
            cos,
            sin,
            heads=profile.num_heads,
            head_dim=profile.head_dim,
            rotary_dim=rotary_dim,
        )
    if profile.online_attention:
        from .turbo_attention import online_attention

        attended = online_attention(
            network,
            op.cast(network, q, v.dtype),
            op.cast(network, k, v.dtype),
            v,
            heads=profile.num_heads,
            head_dim=profile.head_dim,
            name=f"{prefix}.attn.native_attention",
        )
    elif cos is not None:
        attended = op.native_attention(
            network,
            op.cast(network, q, v.dtype) if profile.fp32_residual else q,
            op.cast(network, k, v.dtype) if profile.fp32_residual else k,
            v,
            heads=profile.num_heads,
            head_dim=profile.head_dim,
            name=f"{prefix}.attn.native_attention",
        )
    else:
        attended = _native_attention(
            network,
            op.cast(network, q, v.dtype) if profile.fp32_residual else q,
            op.cast(network, k, v.dtype) if profile.fp32_residual else k,
            v,
            rows=rows,
            profile=profile,
            name=f"{prefix}.attn.native_attention",
        )
    return op.linear(network, attended, weights[f"{prefix}.attn.to_out.0.weight"])


def _refine_text(
    network,
    text,
    weights,
    profile: MiniMaxH3Config,
    *,
    consume_weights: bool = False,
):
    context_linear = op.bf16_linear_with_fused_bias if profile.turbo else op.linear
    hidden = context_linear(
        network, text, weights["context_embedder.weight"], weights["context_embedder.bias"]
    )
    rows = -1
    for index in range(profile.num_refiner_layers):
        prefix = f"token_refiner.refiner_blocks.{index}"
        normalized = op.rms_norm(
            network,
            hidden,
            weights[f"{prefix}.norm1.weight"],
            profile.hidden_size,
            profile.norm_eps,
        )
        update = _attention_block(
            network,
            normalized,
            weights,
            prefix,
            profile,
            rows,
            consume_weights=consume_weights,
        )
        hidden = network.add_elementwise(hidden, update, trt.ElementWiseOperation.SUM).get_output(0)
        normalized = op.rms_norm(
            network,
            hidden,
            weights[f"{prefix}.norm2.weight"],
            profile.hidden_size,
            profile.norm_eps,
        )
        update = op.swiglu(
            network,
            normalized,
            weights[f"{prefix}.ff.net.0.proj.weight"],
            weights[f"{prefix}.ff.net.2.weight"],
            profile.ffn_dim,
        )
        hidden = network.add_elementwise(hidden, update, trt.ElementWiseOperation.SUM).get_output(0)
    return op.rms_norm(
        network,
        op.cast(network, hidden, trt.float32) if profile.fp32_residual else hidden,
        weights["token_refiner.final_norm.weight"],
        profile.hidden_size,
        profile.norm_eps,
    )


def _packed_hidden(
    network,
    video,
    audio,
    text,
    weights,
    profile: MiniMaxH3Config,
    *,
    consume_weights: bool = False,
):
    """Project and pack text | audio | video exactly like the Diffusers model."""

    text_hidden = _refine_text(
        network,
        text,
        weights,
        profile,
        consume_weights=consume_weights,
    )
    audio_hidden = op.linear(
        network, audio, weights["audio_proj_in.weight"], weights["audio_proj_in.bias"], bf16=False
    )
    audio_hidden = op.cast(network, audio_hidden, trt.bfloat16)
    video_hidden = op.linear(
        network, video, weights["proj_in.weight"], weights["proj_in.bias"], bf16=False
    )
    video_hidden = op.cast(network, video_hidden, trt.bfloat16)
    # The author concatenates BF16 media projections with the token refiner's
    # FP32 RMSNorm result. This promotes the joint residual stream to FP32.
    if profile.fp32_residual:
        audio_hidden = op.cast(network, audio_hidden, trt.float32)
        video_hidden = op.cast(network, video_hidden, trt.float32)
    packed = network.add_concatenation((text_hidden, audio_hidden, video_hidden))
    packed.axis = 0
    return packed.get_output(0)


def _transformer_block(
    network,
    hidden,
    block_modulation,
    adaln_indices,
    cos,
    sin,
    weights,
    profile: MiniMaxH3Config,
    index: int,
    *,
    consume_weights: bool = False,
):
    """Add one native H3 transformer block and return its residual stream."""

    rows = -1
    prefix = f"transformer_blocks.{index}"
    selected = op.gather_rows(network, block_modulation, adaln_indices)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        _slice_modulation(network, selected, part, profile.hidden_size) for part in range(6)
    )
    normalized = op.rms_norm(
        network,
        hidden,
        weights[f"{prefix}.norm1.weight"],
        profile.hidden_size,
        profile.norm_eps,
    )
    normalized = op.modulate(network, normalized, shift_msa, scale_msa)
    update = _attention_block(
        network,
        normalized,
        weights,
        prefix,
        profile,
        rows,
        cos=cos,
        sin=sin,
        consume_weights=consume_weights,
    )
    hidden = op.gated_residual(
        network, hidden, update, gate_msa, fp32_residual=profile.fp32_residual
    )

    normalized = op.rms_norm(
        network,
        hidden,
        weights[f"{prefix}.norm2.weight"],
        profile.hidden_size,
        profile.norm_eps,
    )
    normalized = op.modulate(network, normalized, shift_mlp, scale_mlp)
    update = op.swiglu(
        network,
        normalized,
        weights[f"{prefix}.ff.net.0.proj.weight"],
        weights[f"{prefix}.ff.net.2.weight"],
        profile.ffn_dim,
    )
    return op.gated_residual(network, hidden, update, gate_mlp, fp32_residual=profile.fp32_residual)


def _final_hidden(network, hidden, timestep_indices, final_modulation, weights, profile):
    selected = op.gather_rows(network, final_modulation, timestep_indices)
    final_shift = _slice_modulation(network, selected, 0, profile.hidden_size)
    final_scale = _slice_modulation(network, selected, 1, profile.hidden_size)
    hidden = op.rms_norm(
        network, hidden, weights["norm_out.norm.weight"], profile.hidden_size, profile.norm_eps
    )
    if profile.fp32_residual:
        # The author adds one to the final BF16 scale before the FP32 multiply.
        one = op.cast(
            network, op.constant(network, np.ones((1, 1), dtype=np.float32)), trt.bfloat16
        )
        gain = network.add_elementwise(final_scale, one, trt.ElementWiseOperation.SUM).get_output(0)
        hidden = network.add_elementwise(
            hidden, op.cast(network, gain, trt.float32), trt.ElementWiseOperation.PROD
        ).get_output(0)
        hidden = network.add_elementwise(
            hidden, op.cast(network, final_shift, trt.float32), trt.ElementWiseOperation.SUM
        ).get_output(0)
    else:
        hidden = op.modulate(network, hidden, final_shift, final_scale)
    return op.cast(network, hidden, trt.float32)


def _mark_sliced_velocity_outputs(network, hidden, weights, video_reference, audio_reference):
    """Project only rows consumed by the audio and video scheduler updates."""

    audio_hidden = op.slice_rows_like_from_end(
        network, hidden, audio_reference, trailing_reference=video_reference
    )
    video_hidden = op.slice_rows_like_from_end(network, hidden, video_reference)
    video = op.linear(
        network,
        video_hidden,
        weights["proj_out.weight"],
        weights["proj_out.bias"],
        bf16=False,
    )
    audio = op.linear(
        network,
        audio_hidden,
        weights["audio_proj_out.weight"],
        weights["audio_proj_out.bias"],
        bf16=False,
    )
    video.name = "video_velocity"
    audio.name = "audio_velocity"
    network.mark_output(video)
    network.mark_output(audio)


def _native_builder(
    verbose: bool,
    workspace_bytes: int | None,
    *,
    weight_streaming: bool = False,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    op.configure_builder(config, weight_streaming=weight_streaming)
    # Leave TensorRT-RTX at its device-derived maximum unless the caller
    # explicitly asks for a smaller tactic workspace. The largest dense plans
    # use the TensorRT default workspace limit.
    if workspace_bytes is not None:
        op.configure_workspace(
            config,
            workspace_bytes,
            default_bytes=DENOISER_DEFAULT_WORKSPACE_BYTES,
        )
    # Hugging Face keeps TF32 disabled for the FP32 input/output projections.
    config.clear_flag(trt.BuilderFlag.TF32)
    return logger, builder, network, config


def _add_dynamic_profile(
    builder,
    config,
    profile: MiniMaxH3Config,
    *,
    video_inputs: tuple[str, ...] = (),
    audio_inputs: tuple[str, ...] = (),
    text_inputs: tuple[str, ...] = (),
    packed_inputs: tuple[str, ...] = (),
) -> None:
    optimization = builder.create_optimization_profile()
    text_shapes = (
        profile.min_text_rows,
        profile.opt_text_rows,
        profile.text_rows,
    )
    packed_shapes = (
        profile.min_sequence_length,
        profile.opt_sequence_length,
        profile.sequence_length,
    )
    for name in video_inputs:
        optimization.set_shape(
            name,
            min=(profile.min_video_rows, profile.video_patch_dim),
            opt=(profile.opt_video_rows, profile.video_patch_dim),
            max=(profile.video_rows, profile.video_patch_dim),
        )
    for name in audio_inputs:
        optimization.set_shape(
            name,
            min=(profile.min_audio_rows, profile.audio_in_channels),
            opt=(profile.opt_audio_rows, profile.audio_in_channels),
            max=(profile.audio_rows, profile.audio_in_channels),
        )
    for name in text_inputs:
        optimization.set_shape(
            name,
            min=(text_shapes[0], profile.text_dim),
            opt=(text_shapes[1], profile.text_dim),
            max=(text_shapes[2], profile.text_dim),
        )
    for name in packed_inputs:
        width = 3 if name == "position_ids" else profile.hidden_size
        if name in ("adaln_indices", "timestep_indices"):
            shapes = tuple((rows,) for rows in packed_shapes)
        else:
            shapes = tuple((rows, width) for rows in packed_shapes)
        optimization.set_shape(name, min=shapes[0], opt=shapes[1], max=shapes[2])
    config.add_optimization_profile(optimization)


def _add_first_block_cache_profiles(
    builder,
    config,
    profile: MiniMaxH3Config,
    **binding_groups,
) -> None:
    """Use one dynamic profile for the complete requested media envelope."""

    _add_dynamic_profile(builder, config, profile, **binding_groups)


def _serialize(
    *,
    logger,
    builder,
    network,
    config,
    weights: dict,
    consume_weights: bool,
    label: str,
    output_path: str | Path | None,
) -> bytes | dict[str, int | str]:
    plan = None
    record = None
    try:
        if output_path is None:
            plan = builder.build_serialized_network(network, config)
        else:
            record = trt_compat.build_serialized_network_to_file(
                builder, network, config, output_path
            )
    finally:
        op.release_weight_buffers(network)
        if consume_weights:
            weights.clear()
    if output_path is None and plan is None:
        raise RuntimeError(f"TensorRT failed to build MiniMax-H3 {label} engine")
    del network, config, builder, logger
    gc.collect()
    return record if record is not None else bytes(plan)


def _require_first_block_cache_profile(profile: MiniMaxH3Config) -> None:
    profile.validate()
    if not profile.first_block_cache:
        raise ValueError("MiniMax-H3 split DiT plans require profile.first_block_cache=True")


@op.cleanup_failed_build
def build_dit_head_engine(
    weights: dict,
    profile: MiniMaxH3Config,
    *,
    verbose: bool = False,
    consume_weights: bool = False,
    workspace_bytes: int | None = None,
    weight_streaming: bool = False,
    output_path: str | Path | None = None,
) -> bytes | dict[str, int | str]:
    """Build packing, text refinement, block zero, and the native cache metric."""

    _require_first_block_cache_profile(profile)
    logger, builder, network, config = _native_builder(
        verbose, workspace_bytes, weight_streaming=weight_streaming
    )
    video = network.add_input("video_hidden_states", trt.float32, (-1, profile.video_patch_dim))
    audio = network.add_input("audio_hidden_states", trt.float32, (-1, profile.audio_in_channels))
    text = network.add_input("encoder_hidden_states", trt.float32, (-1, profile.text_dim))
    positions = network.add_input("position_ids", trt.float32, (-1, 3))
    adaln_indices = network.add_input("adaln_indices", trt.int32, (-1,))
    block_modulation = network.add_input(
        "block_modulation_0",
        trt.bfloat16,
        (profile.adaln_table_rows, 6, profile.hidden_size),
    )
    previous_head_residual = network.add_input(
        "previous_head_residual",
        trt.float32 if profile.fp32_residual else trt.bfloat16,
        (-1, profile.hidden_size),
    )
    _add_first_block_cache_profiles(
        builder,
        config,
        profile,
        video_inputs=("video_hidden_states",),
        audio_inputs=("audio_hidden_states",),
        text_inputs=("encoder_hidden_states",),
        packed_inputs=("position_ids", "adaln_indices", "previous_head_residual"),
    )

    pre_block_hidden = _packed_hidden(
        network,
        video,
        audio,
        text,
        weights,
        profile,
        consume_weights=consume_weights,
    )
    cos, sin = _rope_tables(network, positions, profile)
    head_hidden = _transformer_block(
        network,
        pre_block_hidden,
        block_modulation,
        adaln_indices,
        cos,
        sin,
        weights,
        profile,
        0,
        consume_weights=consume_weights,
    )
    head_residual = network.add_elementwise(
        head_hidden, pre_block_hidden, trt.ElementWiseOperation.SUB
    ).get_output(0)

    # This is the FirstBlockCache decision used by Sol-Engine/Diffusers:
    # sum(abs(current - previous)) / max(sum(abs(previous)), eps). Keep the
    # large tensors in BF16 and expose only the one-element FP32 result.
    delta = network.add_elementwise(
        head_residual, previous_head_residual, trt.ElementWiseOperation.SUB
    ).get_output(0)
    delta_abs = network.add_unary(delta, trt.UnaryOperation.ABS).get_output(0)
    previous_abs = network.add_unary(previous_head_residual, trt.UnaryOperation.ABS).get_output(0)
    delta_abs = op.cast(network, delta_abs, trt.float32)
    previous_abs = op.cast(network, previous_abs, trt.float32)
    reduce_axes = (1 << 0) | (1 << 1)
    numerator = network.add_reduce(
        delta_abs, trt.ReduceOperation.SUM, reduce_axes, True
    ).get_output(0)
    denominator = network.add_reduce(
        previous_abs, trt.ReduceOperation.SUM, reduce_axes, True
    ).get_output(0)
    epsilon = op.constant(network, np.full((1, 1), 1.0e-8, dtype=np.float32))
    denominator = network.add_elementwise(
        denominator, epsilon, trt.ElementWiseOperation.MAX
    ).get_output(0)
    metric = network.add_elementwise(
        numerator, denominator, trt.ElementWiseOperation.DIV
    ).get_output(0)
    metric = _guard_dense_cache_metric(
        network, metric, delta_abs, previous_abs, video, audio, adaln_indices
    )
    metric_shape = network.add_shuffle(metric)
    metric_shape.reshape_dims = (1,)
    cache_metric = metric_shape.get_output(0)

    head_hidden.name = "head_hidden"
    head_residual.name = "head_residual"
    cache_metric.name = "cache_metric"
    network.mark_output(head_hidden)
    network.mark_output(head_residual)
    network.mark_output(cache_metric)
    op.validate_native_network(
        network,
        expected_attentions=profile.num_refiner_layers + 1,
        online_attention=profile.online_attention,
        label="DiT FirstBlockCache head",
    )
    print(
        f"[minimax-h3] building native DiT cache head: "
        f"packed={profile.min_sequence_length}..{profile.sequence_length}, devices=1",
        file=sys.stderr,
    )
    return _serialize(
        logger=logger,
        builder=builder,
        network=network,
        config=config,
        weights=weights,
        consume_weights=consume_weights,
        label="DiT FirstBlockCache head",
        output_path=output_path,
    )


@op.cleanup_failed_build
def build_dit_tail_engine(
    weights: dict,
    profile: MiniMaxH3Config,
    *,
    verbose: bool = False,
    consume_weights: bool = False,
    workspace_bytes: int | None = None,
    weight_streaming: bool = False,
    output_path: str | Path | None = None,
    block_start: int = 1,
    block_end: int | None = None,
) -> bytes | dict[str, int | str]:
    """Build blocks one through 49 and expose their reusable total residual."""

    _require_first_block_cache_profile(profile)
    blocks = _tail_block_range(profile, block_start, block_end)
    logger, builder, network, config = _native_builder(
        verbose, workspace_bytes, weight_streaming=weight_streaming
    )
    head_hidden = network.add_input(
        "head_hidden",
        trt.float32 if profile.fp32_residual else trt.bfloat16,
        (-1, profile.hidden_size),
    )
    positions = network.add_input("position_ids", trt.float32, (-1, 3))
    adaln_indices = network.add_input("adaln_indices", trt.int32, (-1,))
    _add_first_block_cache_profiles(
        builder,
        config,
        profile,
        packed_inputs=("head_hidden", "position_ids", "adaln_indices"),
    )
    block_modulations = {
        index: network.add_input(
            f"block_modulation_{index}",
            trt.bfloat16,
            (profile.adaln_table_rows, 6, profile.hidden_size),
        )
        for index in blocks
    }
    cos, sin = _rope_tables(network, positions, profile)
    hidden = head_hidden
    for index in blocks:
        hidden = _transformer_block(
            network,
            hidden,
            block_modulations[index],
            adaln_indices,
            cos,
            sin,
            weights,
            profile,
            index,
            consume_weights=consume_weights,
        )
    # Turbo never reuses a tail. Preserve the split-plan binding name, but
    # transfer the final hidden state directly, avoiding a BF16 subtract/add
    # round trip that belongs only to FirstBlockCache reconstruction.
    tail_residual = (
        hidden
        if profile.turbo
        else network.add_elementwise(hidden, head_hidden, trt.ElementWiseOperation.SUB).get_output(
            0
        )
    )
    tail_residual.name = "tail_residual"
    network.mark_output(tail_residual)
    op.validate_native_network(
        network,
        expected_attentions=len(blocks),
        online_attention=profile.online_attention,
        label="DiT FirstBlockCache tail",
    )
    print(
        f"[minimax-h3] building native DiT cache tail: blocks={blocks.start}-{blocks.stop - 1}, "
        f"packed={profile.min_sequence_length}..{profile.sequence_length}, devices=1",
        file=sys.stderr,
    )
    return _serialize(
        logger=logger,
        builder=builder,
        network=network,
        config=config,
        weights=weights,
        consume_weights=consume_weights,
        label="DiT FirstBlockCache tail",
        output_path=output_path,
    )


@op.cleanup_failed_build
def build_dit_finish_engine(
    weights: dict,
    profile: MiniMaxH3Config,
    *,
    verbose: bool = False,
    consume_weights: bool = False,
    workspace_bytes: int | None = None,
    weight_streaming: bool = False,
    output_path: str | Path | None = None,
) -> bytes | dict[str, int | str]:
    """Apply a selected tail residual, final norm, and consumed-row projections."""

    _require_first_block_cache_profile(profile)
    logger, builder, network, config = _native_builder(
        verbose, workspace_bytes, weight_streaming=weight_streaming
    )
    head_hidden = network.add_input(
        "head_hidden",
        trt.float32 if profile.fp32_residual else trt.bfloat16,
        (-1, profile.hidden_size),
    )
    tail_residual = network.add_input(
        "tail_residual",
        trt.float32 if profile.fp32_residual else trt.bfloat16,
        (-1, profile.hidden_size),
    )
    timestep_indices = network.add_input("timestep_indices", trt.int32, (-1,))
    video = network.add_input("video_hidden_states", trt.float32, (-1, profile.video_patch_dim))
    audio = network.add_input("audio_hidden_states", trt.float32, (-1, profile.audio_in_channels))
    _add_first_block_cache_profiles(
        builder,
        config,
        profile,
        video_inputs=("video_hidden_states",),
        audio_inputs=("audio_hidden_states",),
        packed_inputs=("head_hidden", "tail_residual", "timestep_indices"),
    )
    final_modulation = network.add_input(
        "final_modulation", trt.bfloat16, (profile.max_timestep_count, 2, profile.hidden_size)
    )
    hidden = (
        tail_residual
        if profile.turbo
        else network.add_elementwise(
            head_hidden, tail_residual, trt.ElementWiseOperation.SUM
        ).get_output(0)
    )
    hidden = _final_hidden(network, hidden, timestep_indices, final_modulation, weights, profile)
    _mark_sliced_velocity_outputs(network, hidden, weights, video, audio)
    op.validate_native_network(
        network,
        expected_attentions=0,
        label="DiT FirstBlockCache finish",
    )
    print(
        f"[minimax-h3] building native DiT cache finish: "
        f"packed={profile.min_sequence_length}..{profile.sequence_length}, devices=1",
        file=sys.stderr,
    )
    return _serialize(
        logger=logger,
        builder=builder,
        network=network,
        config=config,
        weights=weights,
        consume_weights=consume_weights,
        label="DiT FirstBlockCache finish",
        output_path=output_path,
    )
