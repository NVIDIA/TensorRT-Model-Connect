# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MoE router, resident BF16 routed experts, combiner, and expert stack writer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .trt_ops import TrtGraph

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
    weights = g.cast(top_vals, trt.bfloat16)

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
        g.cast(g.mul(gate_act, up), trt.bfloat16), down_w, out_dtype=trt.float32, fp32_accum=True
    )
    shared_gate = g.sigmoid(g.linear(hidden, sgate_w, out_dtype=trt.float32, fp32_accum=True))
    shared_out = g.mul(shared, shared_gate)
    return hidden, top_ids, weights, shared_out, inject


def routed_experts(
    g: TrtGraph,
    tokens: trt.ITensor,
    selected: trt.ITensor,
    gate_up: trt.ITensor,
    down: trt.ITensor,
    config: Qwen4MoeTextConfig,
    *,
    batched: bool,
) -> trt.ITensor:
    """Selected BF16 SwiGLU expert outputs ``[rows, top_k, hidden]`` from resident expert stacks.

    ``gate_up`` ``[experts, 2 * inter, hidden]`` and ``down`` ``[experts, hidden, inter]`` are the
    checkpoint's BF16 stacks of one layer. ``batched=False`` gathers each row's selected expert
    matrices before the GEMMs, which reads ``rows * top_k`` matrices: the fast layout for one
    decode row. ``batched=True`` runs every expert on every row as one batched GEMM per
    projection, which reads each expert once whatever the row count, then takes each row's
    selected outputs: the fast layout for prompt chunks. Both keep the FP32 GEMMs, the FP32 SiLU
    product rounded to BF16 before ``down_proj``, and the BF16 expert outputs.
    """
    import tensorrt as trt

    h_size = config.hidden_size
    inter = config.moe_intermediate_size
    top_k = config.num_experts_per_tok
    if tokens.dtype != trt.bfloat16 or tuple(tokens.shape)[1:] != (h_size,):
        raise ValueError(f"Expected BF16 expert input tokens of width {h_size}")

    def matmul(lhs: trt.ITensor, rhs: trt.ITensor) -> trt.ITensor:
        return g.n.add_matrix_multiply(
            g.cast(lhs, trt.float32),
            trt.MatrixOperation.NONE,
            g.cast(rhs, trt.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def swiglu(gate_up_out: trt.ITensor) -> trt.ITensor:
        gate = g.columns(gate_up_out, 0, inter)
        up = g.columns(gate_up_out, inter, 2 * inter)
        return g.cast(g.mul(g.silu(gate, out_dtype=trt.float32), up), trt.bfloat16)

    if batched:
        # [1, rows, hidden] x [experts, hidden, 2 * inter] -> [experts, rows, 2 * inter].
        act = swiglu(matmul(g.reshape(tokens, (1, -1, h_size)), gate_up))
        outputs = g.permute(g.cast(matmul(act, down), trt.bfloat16), (1, 0, 2))
        picked = g.n.add_gather(outputs, selected, 1)
        picked.num_elementwise_dims = 1  # row n takes its own top-k experts
        return picked.get_output(0)

    ids = g.reshape(selected, (-1,))
    rows = g.reshape(g.concat([g.reshape(tokens, (-1, 1, h_size))] * top_k, axis=1), (-1, 1, h_size))
    act = swiglu(matmul(rows, g.gather(gate_up, ids, 0)))
    result = g.cast(matmul(act, g.gather(down, ids, 0)), trt.bfloat16)
    return g.reshape(result, (-1, top_k, h_size))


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
    mixed = g.cast(g.add(routed, g.cast(shared, trt.float32)), trt.bfloat16)
    return inject_block(g, hyper, mixed, inject, config)


def write_layer_expert_stacks(
    checkpoint: SafetensorsCheckpoint,
    writer,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
) -> None:
    """Write the BF16 ``gate_up_proj`` then ``down_proj`` stacks of ``layer_idx`` to one section.

    The runtime uploads each section to the GPU once and binds it as the ``gate_up_proj`` and
    ``down_proj`` inputs of the MoE engines.
    """
    n_experts = config.num_experts
    h_size = config.hidden_size
    inter = config.moe_intermediate_size
    prefix = f"model.language_model.layers.{layer_idx}.mlp.experts"
    stacks = (
        checkpoint.tensor(f"{prefix}.gate_up_proj", ml_dtypes.bfloat16, (n_experts, 2 * inter, h_size)),
        checkpoint.tensor(f"{prefix}.down_proj", ml_dtypes.bfloat16, (n_experts, h_size, inter)),
    )
    with writer.open_section(expert_section(layer_idx)) as out:
        for stack in stacks:
            for expert_id in range(n_experts):
                out.write(memoryview(np.ascontiguousarray(stack[expert_id]).view(np.uint8)).cast("B"))


def expert_section(layer_idx: int) -> str:
    """Bundle section holding the routed expert stacks of one decoder layer."""
    return f"experts.{layer_idx}.bin"
