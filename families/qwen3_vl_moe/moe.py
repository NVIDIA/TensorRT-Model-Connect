# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routed SwiGLU experts with the official router and accumulation boundaries."""

import numpy as np
import tensorrt as trt
from . import graph_ops


def add_moe(network, hidden, weights, prefix, *, top_k, dtype, batched=False, experts=None):
    """Routed experts of one layer.

    ``batched=False`` gathers each row's selected expert weights before the
    GEMMs, which reads ``rows * top_k`` expert matrices: the fast layout for one
    decode row. ``batched=True`` runs every expert on every row as one batched
    GEMM per projection, which reads each expert matrix once whatever the row
    count, then picks each row's selected outputs: the fast layout for prompt
    chunks. ``experts`` optionally supplies the gate, up and down stacks as
    tensors (engine inputs) instead of constants. Routing and the ascending-ID
    BF16 accumulation are the same in both layouts.
    """
    width = hidden.shape[-1]
    expert_count = weights[prefix + ".router"].shape[-1]
    logits = graph_ops.add_matmul_rhs_constant(
        network, hidden, width, expert_count, weights[prefix + ".router"], dtype=dtype
    )
    # HF normalizes in FP32, then rounds router probabilities to the work dtype.
    if logits.dtype != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    probability = network.add_softmax(logits)
    probability.axes = 1 << 1
    top = network.add_topk(probability.get_output(0), trt.TopKOperation.MAX, top_k, 1 << 1)
    values, indices = top.get_output(0), top.get_output(1)
    total = network.add_reduce(values, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    normalized = network.add_elementwise(values, total, trt.ElementWiseOperation.DIV).get_output(0)
    if normalized.dtype != hidden.dtype:
        normalized = network.add_cast(normalized, hidden.dtype).get_output(0)

    def constant(value, storage=dtype, runtime=hidden.dtype):
        tensor = graph_ops.add_constant(network, value.shape, value, dtype=storage)
        return (
            tensor if tensor.dtype == runtime else network.add_cast(tensor, runtime).get_output(0)
        )

    def reshape(tensor, dims):
        layer = network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def matmul(lhs, rhs):
        return network.add_matrix_multiply(
            lhs, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
        ).get_output(0)

    def swiglu(projected_gate, projected_up):
        swish = graph_ops.add_silu(network, projected_gate)
        return network.add_elementwise(
            swish, projected_up, trt.ElementWiseOperation.PROD
        ).get_output(0)

    # The reference visits experts in ascending ID order and updates the BF16
    # accumulator after each contribution. Both expert layouts produce each
    # row's selected outputs in that order.
    sort = network.add_topk(
        network.add_cast(indices, trt.float32).get_output(0),
        trt.TopKOperation.MIN,
        top_k,
        1 << 1,
    )
    sorted_ids = network.add_cast(sort.get_output(0), trt.int32).get_output(0)
    stacks = experts
    if stacks is None:
        stacks = [
            constant(weights[prefix + ".experts." + name]) for name in ("w_gate", "w_up", "w_down")
        ]

    def gathered(rows, ids, gate_stack, up_stack, down_stack):
        # Gather each row's selected weights before GEMM. The expert batch is
        # K, rather than E, so unselected expert weights are not read.
        lhs = reshape(rows, (0, 1, 1, width))

        def project(value, stack):
            return matmul(value, network.add_gather(stack, ids, 0).get_output(0))

        activation = swiglu(project(lhs, gate_stack), project(lhs, up_stack))
        return reshape(project(activation, down_stack), (-1, top_k, width))

    def batched_layout(rows, ids, gate_stack, up_stack, down_stack):
        # [1, N, in] x [E, in, out] -> [E, N, out]: one batched GEMM per
        # projection reads each expert matrix once whatever the row count.
        lhs = reshape(rows, (1, -1, width))
        activation = swiglu(matmul(lhs, gate_stack), matmul(lhs, up_stack))
        outputs = network.add_shuffle(matmul(activation, down_stack))
        outputs.first_transpose = (1, 0, 2)  # [N, E, width]
        picked = network.add_gather(outputs.get_output(0), ids, 1)
        picked.num_elementwise_dims = 1  # row n takes its own top-k experts
        return picked.get_output(0)

    selected = (batched_layout if batched else gathered)(hidden, sorted_ids, *stacks)

    probabilities = network.add_gather(normalized, sort.get_output(1), 1)
    probabilities.num_elementwise_dims = 1
    scale = reshape(probabilities.get_output(0), (0, top_k, 1))
    weighted_output = network.add_elementwise(
        selected, scale, trt.ElementWiseOperation.PROD
    ).get_output(0)
    accumulated = None
    for offset in range(top_k):
        index = constant(np.array([offset], dtype=np.int32), np.int32, trt.int32)
        contribution = network.add_gather(weighted_output, index, 1).get_output(0)
        accumulated = (
            contribution
            if accumulated is None
            else network.add_elementwise(
                accumulated, contribution, trt.ElementWiseOperation.SUM
            ).get_output(0)
        )
    return reshape(accumulated, (-1, width))
