# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned pre-norm attention and LayerScale blocks."""

from __future__ import annotations

import numpy as np

from . import graph as g


def _linear(network, hidden, weights, name, *, bias_required=True, dtype=np.float32, quant=None):
    """One projection ``name`` (checkpoint name without ``.weight``), FP8 when ``quant`` says so."""
    bias = weights[f"{name}.bias"] if bias_required else weights.get(f"{name}.bias")
    matmul = None if quant is None else quant.matmul(name)
    weight = None if matmul is not None else weights[f"{name}.weight"]
    return g.add_linear(network, hidden, weight, bias, dtype=dtype, matmul=matmul)


def build_layers(network, hidden, weights, cfg, *, dtype=np.float32, quant=None):
    """Run the checkpoint's transformer layers over all class, register, and patch rows.

    ``dtype`` is the work precision of the layers; ``quant`` (a
    ``Dinov2WithRegistersQuantContext``) routes its projections through FP8 Q/DQ.
    """
    width = cfg["hidden_size"]
    for index in range(cfg["num_layers"]):
        layer = f"encoder.layer.{index}"

        normed = g.add_layer_norm(
            network,
            hidden,
            weights[f"{layer}.norm1.weight"],
            weights[f"{layer}.norm1.bias"],
            cfg["eps"],
        )
        projections = []
        for name in ("query", "key", "value"):
            projections.append(
                _linear(
                    network,
                    normed,
                    weights,
                    f"{layer}.attention.attention.{name}",
                    bias_required=cfg["qkv_bias"],
                    dtype=dtype,
                    quant=quant,
                )
            )
        attention = g.add_attention(
            network, *projections, num_heads=cfg["num_heads"], head_dim=cfg["head_dim"]
        )
        attention = _linear(
            network, attention, weights, f"{layer}.attention.output.dense", dtype=dtype, quant=quant
        )
        attention = g.add_scale(
            network, attention, weights[f"{layer}.layer_scale1.lambda1"], dtype=dtype
        )
        hidden = g.add_sum(network, hidden, attention)

        normed = g.add_layer_norm(
            network,
            hidden,
            weights[f"{layer}.norm2.weight"],
            weights[f"{layer}.norm2.bias"],
            cfg["eps"],
        )
        inner = _linear(network, normed, weights, f"{layer}.mlp.fc1", dtype=dtype, quant=quant)
        inner = g.add_gelu(network, inner, dtype=dtype)
        inner = _linear(network, inner, weights, f"{layer}.mlp.fc2", dtype=dtype, quant=quant)
        inner = g.add_scale(network, inner, weights[f"{layer}.layer_scale2.lambda1"], dtype=dtype)
        hidden = g.add_sum(network, hidden, inner)
        assert int(hidden.shape[-1]) == width
    return hidden
