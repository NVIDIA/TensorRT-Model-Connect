# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hyper-connection residual stream reading, injection, and final collapse for Qwen4-MoE."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig
from .trt_ops import TrtGraph


def _read_streams(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    prefix: str,
    config: Qwen4MoeTextConfig,
    *,
    inject: bool,
) -> tuple[trt.ITensor, trt.ITensor | None]:
    streams = config.hc_count
    width = config.hidden_size
    channels = config.hc_hidden_size
    rank = config.hc_lowrank
    if hyper.dtype != g.dtype or tuple(hyper.shape)[1:] != (channels,):
        raise ValueError(f"Expected model-precision hyper-connection tensor of width {channels}")

    gamma = checkpoint.bf16(f"{prefix}.hc_norm.weight", (channels,), fp32=True).reshape(
        1, streams, width
    )
    normed = g.rms_norm_zero_centered(
        g.reshape(hyper, (0, streams, width)),
        gamma,
        config.rms_norm_eps,
        axis=2,
        out_dtype=g.dtype,
    )
    flat = g.reshape(normed, (0, channels))

    inv_streams = g.scalar(1.0 / streams, 2, np.float32)
    down_w = checkpoint.bf16(f"{prefix}.input_mix_weight_down.weight", (rank, channels))
    low = g.mul(g.linear(flat, down_w, out_dtype=trt.float32, fp32_accum=True), inv_streams)
    low = g.silu(low, out_dtype=g.dtype)

    up_w = checkpoint.bf16(f"{prefix}.input_mix_weight_up.weight", (channels, rank))
    mix_logits = g.linear(low, up_w, out_dtype=trt.float32, fp32_accum=True)
    mix_weights = g.cast(g.sigmoid(mix_logits), g.dtype)
    weighted = g.mul(
        g.cast(g.reshape(mix_weights, (0, streams, width)), trt.float32),
        g.cast(normed, trt.float32),
    )
    mixed = g.n.add_reduce(weighted, trt.ReduceOperation.AVG, 1 << 1, keep_dims=False).get_output(0)
    mixed_bf16 = g.cast(mixed, g.dtype)

    if not inject:
        return mixed_bf16, None

    inject_w = checkpoint.bf16(f"{prefix}.block_inject_weight.weight", (streams, channels))
    inject_logits = g.mul(
        g.linear(flat, inject_w, out_dtype=trt.float32, fp32_accum=True), inv_streams
    )
    inject_scale = g.cast(
        g.mul(g.sigmoid(inject_logits), g.scalar(2.0, 2, np.float32)), g.dtype
    )
    return mixed_bf16, inject_scale


def read_for_block(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    prefix: str,
    config: Qwen4MoeTextConfig,
) -> tuple[trt.ITensor, trt.ITensor]:
    mixed, weights = _read_streams(g, hyper, checkpoint, prefix, config, inject=True)
    assert weights is not None
    return mixed, weights


def inject_block(
    g: TrtGraph,
    hyper: trt.ITensor,
    result: trt.ITensor,
    weights: trt.ITensor,
    config: Qwen4MoeTextConfig,
) -> trt.ITensor:
    streams = config.hc_count
    width = config.hidden_size
    channels = config.hc_hidden_size
    if result.dtype != g.dtype or tuple(result.shape)[1:] != (width,):
        raise ValueError(f"Expected model-precision block output of width {width}")
    scaled = g.mul(
        g.cast(g.reshape(result, (0, 1, width)), trt.float32),
        g.cast(g.reshape(weights, (0, streams, 1)), trt.float32),
    )
    out = g.add(g.cast(hyper, trt.float32), g.reshape(scaled, (0, channels)))
    return g.cast(out, g.dtype)


def gated_sublayer(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    prefix: str,
    config: Qwen4MoeTextConfig,
    block,
    outputs=None,
):
    mixed, weights = read_for_block(g, hyper, checkpoint, prefix, config)
    if outputs is not None:
        outputs["next_mix"] = mixed
    result, state = block(mixed)
    return inject_block(g, hyper, result, weights, config), state


def collapse_residual(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    config: Qwen4MoeTextConfig,
) -> trt.ITensor:
    mixed, _ = _read_streams(
        g, hyper, checkpoint, "model.language_model.hyper_connection_mixer", config, inject=False
    )
    return mixed
