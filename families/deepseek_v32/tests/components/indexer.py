# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-backed sparse key selection for DeepSeek V3.2 attention."""

import torch
import torch.nn.functional as F


class SparseIndexer(torch.nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rotary_width = config.qk_rope_head_dim
        self.top_k = config.index_topk
        if not 0 < self.rotary_width <= self.head_dim or self.rotary_width % 2:
            raise ValueError("invalid sparse indexer rotary width")
        shapes = {
            "wq_b.weight": (self.num_heads * self.head_dim, config.q_lora_rank),
            "wk.weight": (self.head_dim, config.hidden_size),
            "k_norm.weight": (self.head_dim,),
            "k_norm.bias": (self.head_dim,),
            "weights_proj.weight": (self.num_heads, config.hidden_size),
        }
        for name, shape in shapes.items():
            value = weights[name]
            if tuple(value.shape) != shape:
                raise ValueError(f"invalid sparse indexer weight shape for {name}")
            self.register_buffer(name.replace(".", "_"), value.float())

    def rotate(self, projected, cos, sin):
        rotary, other = projected.split(
            [self.rotary_width, self.head_dim - self.rotary_width], dim=-1
        )
        left, right = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        return torch.cat((cos * rotary + sin * rotated, other), dim=-1)

    def forward(self, hidden, query, key_states, query_cos, query_sin, key_cos, key_sin, valid):
        # The indexer uses half-split rotation even when MLA uses interleaved RoPE.
        # The validity mask covers padding and the query's causal frontier.
        query = F.linear(query, self.wq_b_weight).reshape(-1, self.num_heads, self.head_dim)
        query = self.rotate(query, query_cos[:, None, :], query_sin[:, None, :])
        keys = F.layer_norm(
            F.linear(key_states, self.wk_weight),
            (self.head_dim,),
            self.k_norm_weight,
            self.k_norm_bias,
            1e-6,
        )
        keys = self.rotate(keys, key_cos, key_sin)
        scores = torch.matmul(query, keys.T) * (self.head_dim**-0.5)
        weights = F.linear(hidden, self.weights_proj_weight) * (self.num_heads**-0.5)
        scores = torch.bmm(weights[:, None, :], scores.relu()).squeeze(1)
        masked = scores.masked_fill(~valid, float("-inf"))
        indices = masked.topk(min(self.top_k, keys.shape[0]), dim=-1).indices
        # A short causal prefix can fill fewer than top_k slots. Keep the indices
        # in range for a gather and give the caller the validity of each slot.
        selected_valid = valid.to(torch.int32).gather(-1, indices).to(torch.bool)
        return indices.to(torch.int32), selected_valid


def read_weight(shard, name, block_size):
    """Read dense weights or dequantize inverse-scaled FP8 checkpoint blocks."""
    weights = shard.get_tensor(name)
    if weights.dtype != torch.float8_e4m3fn:
        return weights.float()
    scales = shard.get_tensor(name + "_scale_inv").float()
    row_block, column_block = block_size
    expected = (
        (weights.shape[0] + row_block - 1) // row_block,
        (weights.shape[1] + column_block - 1) // column_block,
    )
    if tuple(scales.shape) != expected:
        raise ValueError(f"invalid FP8 inverse scale shape for {name}")
    scales = scales.repeat_interleave(row_block, 0).repeat_interleave(column_block, 1)
    return weights.float() * scales[: weights.shape[0], : weights.shape[1]]
