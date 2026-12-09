# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MoE router, parameter-input BF16 expert engine, combiner, and binary writer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .trt_ops import TrtGraph

EXPERT_MAGIC = b"Q4E1"


def route_experts(
    g: TrtGraph,
    hyper: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor, trt.ITensor, trt.ITensor]:
    """Compute MoE router top-k indices/weights, shared expert output, and stream inject gates."""
    import tensorrt as trt

    from .residual import read_for_block
    h_size = config.hidden_size
    n_experts = config.num_experts
    top_k = config.num_experts_per_tok
    shared_inter = config.shared_expert_intermediate_size
    prefix = f"model.language_model.layers.{layer_idx}"

    hidden, inject = read_for_block(g, hyper, checkpoint, prefix + ".mlp_hyper_connection", config)

    gate_w = checkpoint.bf16(f"{prefix}.mlp.gate.weight", (n_experts, h_size))
    router_logits = g.linear(hidden, gate_w, out_dtype=trt.float32, fp32_accum=True)
    probs = g.n.add_softmax(router_logits)
    probs.axes = 1 << 1
    top = g.n.add_topk(probs.get_output(0), trt.TopKOperation.MAX, top_k, 1 << 1)
    top_vals = top.get_output(0)
    top_ids = top.get_output(1)
    if config.norm_topk_prob:
        denom = g.n.add_reduce(top_vals, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True).get_output(
            0
        )
        top_vals = g.div(top_vals, denom)
    weights = g.cast(top_vals, g.dtype)

    up_w = checkpoint.bf16(f"{prefix}.mlp.shared_expert.up_proj.weight", (shared_inter, h_size))
    gate_proj_w = checkpoint.bf16(
        f"{prefix}.mlp.shared_expert.gate_proj.weight", (shared_inter, h_size)
    )
    down_w = checkpoint.bf16(f"{prefix}.mlp.shared_expert.down_proj.weight", (h_size, shared_inter))
    sgate_w = checkpoint.bf16(f"{prefix}.mlp.shared_expert_gate.weight", (1, h_size))

    up = g.linear(hidden, up_w, out_dtype=trt.float32, fp32_accum=True)
    gate_act = g.silu(
        g.linear(hidden, gate_proj_w, out_dtype=trt.float32, fp32_accum=True),
        out_dtype=trt.float32,
    )
    shared = g.linear(
        g.cast(g.mul(gate_act, up), g.dtype), down_w, out_dtype=trt.float32, fp32_accum=True
    )
    shared_gate = g.sigmoid(g.linear(hidden, sgate_w, out_dtype=trt.float32, fp32_accum=True))
    shared_out = g.mul(shared, shared_gate)
    return hidden, top_ids, weights, shared_out, inject


def routed_expert(
    g: TrtGraph, tokens: trt.ITensor, config: Qwen4MoeTextConfig
) -> trt.ITensor:
    """Shared parameter-input BF16 SwiGLU expert engine (fused gate_up_proj + down_proj)."""
    import tensorrt as trt
    h_size = config.hidden_size
    inter = config.moe_intermediate_size
    if tokens.dtype != g.dtype or tuple(tokens.shape)[1:] != (h_size,):
        raise ValueError(f"Expected model-precision expert input tokens of width {h_size}")

    gate_up_w = g.n.add_input("gate_up_proj", g.dtype, (2 * inter, h_size))
    down_w = g.n.add_input("down_proj", g.dtype, (h_size, inter))

    gate_up = g.n.add_matrix_multiply(
        g.cast(tokens, trt.float32),
        trt.MatrixOperation.NONE,
        g.cast(gate_up_w, trt.float32),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    gate = g.columns(gate_up, 0, inter)
    up = g.columns(gate_up, inter, 2 * inter)
    act = g.mul(g.silu(gate, out_dtype=trt.float32), up)
    down = g.n.add_matrix_multiply(
        g.cast(g.cast(act, g.dtype), trt.float32),
        trt.MatrixOperation.NONE,
        g.cast(down_w, trt.float32),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    return g.cast(down, g.dtype)


def combine_experts(
    g: TrtGraph,
    hyper: trt.ITensor,
    inject: trt.ITensor,
    shared: trt.ITensor,
    coefficients: trt.ITensor,
    expert_outputs: trt.ITensor,
    config: Qwen4MoeTextConfig,
) -> trt.ITensor:
    """Weighted sum of routed expert outputs in FP32 plus shared expert, injected into streams."""
    import tensorrt as trt

    from .residual import inject_block
    top_k = config.num_experts_per_tok
    h_size = config.hidden_size
    if (
        tuple(expert_outputs.shape)[1:] != (top_k, h_size)
        or tuple(coefficients.shape)[1:] != (top_k,)
    ):
        raise ValueError("Invalid Qwen4-MoE expert combine tensor dimensions")
    weighted = g.mul(
        g.cast(expert_outputs, trt.float32),
        g.cast(g.reshape(coefficients, (0, top_k, 1)), trt.float32),
    )
    routed = g.n.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False).get_output(0)
    mixed = g.cast(g.add(routed, g.cast(shared, trt.float32)), g.dtype)
    return inject_block(g, hyper, mixed, inject, config)


def write_layer_experts(
    checkpoint: SafetensorsCheckpoint,
    writer,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
) -> None:
    """Stream each BF16 routed expert of ``layer_idx`` into ``expert.<layer>.<id>.bin``."""
    n_experts = config.num_experts
    h_size = config.hidden_size
    inter = config.moe_intermediate_size
    prefix = f"model.language_model.layers.{layer_idx}.mlp.experts"
    gate_up = checkpoint.tensor(
        f"{prefix}.gate_up_proj", ml_dtypes.bfloat16, (n_experts, 2 * inter, h_size)
    )
    down = checkpoint.tensor(
        f"{prefix}.down_proj", ml_dtypes.bfloat16, (n_experts, h_size, inter)
    )
    for expert_id in range(n_experts):
        gu_bytes = np.ascontiguousarray(gate_up[expert_id], dtype=checkpoint.weight_dtype).view(np.uint8)
        dn_bytes = np.ascontiguousarray(down[expert_id], dtype=checkpoint.weight_dtype).view(np.uint8)
        with writer.open_section(f"expert.{layer_idx}.{expert_id}.bin") as out:
            out.write(b"Q4EH" if checkpoint.weight_dtype == np.float16 else EXPERT_MAGIC)
            out.write(memoryview(gu_bytes).cast("B"))
            out.write(memoryview(dn_bytes).cast("B"))
