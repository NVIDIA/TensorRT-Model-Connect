# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V3.2 attention over selected positions in a compressed MLA cache."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...graphs import rms


def rotate_interleaved(value, cosine, sine):
    """Use MLA's interleaved RoPE, whose output is packed as even then odd."""
    half = value.shape[-1] // 2
    cos = cosine[..., :half]
    sin = sine[..., :half]
    even, odd = value[..., ::2], value[..., 1::2]
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)


class SparseMLA(nn.Module):
    """Evaluate one MLA block without materializing expanded keys and values."""

    def __init__(self, config, weights):
        super().__init__()
        self.heads = config.num_attention_heads
        self.rope = config.qk_rope_head_dim
        self.nope = config.qk_nope_head_dim
        self.key_rank = config.kv_lora_rank
        self.value = config.v_head_dim
        self.epsilon = config.rms_norm_eps
        rope_parameters = config.rope_parameters
        self.scale = (self.rope + self.nope) ** -0.5
        if rope_parameters.get("rope_type", "default") != "default":
            factor = rope_parameters.get("factor", 1)
            if factor > 1:
                self.scale *= (1 + 0.1 * rope_parameters.get("mscale_all_dim", 0) * math.log(factor)) ** 2
        shapes = {
            "q_b_proj.weight": (self.heads * (self.nope + self.rope), config.q_lora_rank),
            "kv_a_proj_with_mqa.weight": (self.key_rank + self.rope, config.hidden_size),
            "kv_a_layernorm.weight": (self.key_rank,),
            "kv_b_proj.weight": (self.heads * (self.nope + self.value), self.key_rank),
            "o_proj.weight": (config.hidden_size, self.heads * self.value),
        }
        for key, shape in shapes.items():
            tensor = weights[key]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"invalid MLA checkpoint shape for {key}")
            self.register_buffer(key.replace(".", "_"), tensor.float())

    def compress(self, hidden, cosine, sine):
        latent, position = F.linear(hidden, self.kv_a_proj_with_mqa_weight).split(
            (self.key_rank, self.rope), dim=-1
        )
        latent = rms(latent, self.kv_a_layernorm_weight, self.epsilon)
        return latent, rotate_interleaved(position, cosine, sine)

    def forward(self, query_residual, latent, key_rope, query_cos, query_sin, indices, selected_valid):
        query = F.linear(query_residual, self.q_b_proj_weight).reshape(
            -1, self.heads, self.nope + self.rope
        )
        query_nope, query_rope = query.split((self.nope, self.rope), dim=-1)
        query_rope = rotate_interleaved(query_rope, query_cos[:, None], query_sin[:, None])
        key_project, value_project = self.kv_b_proj_weight.reshape(
            self.heads, self.nope + self.value, self.key_rank
        ).split((self.nope, self.value), dim=1)

        # Move the per-head key projection to the query. Each selected cache
        # row remains one shared latent and one shared rotated key.
        projected_query = torch.bmm(query_nope.transpose(0, 1), key_project).transpose(0, 1)
        selected = indices.long()
        chosen_latent = latent[selected]
        chosen_rope = key_rope[selected]
        scores = torch.bmm(projected_query, chosen_latent.transpose(1, 2))
        scores = scores + torch.bmm(query_rope, chosen_rope.transpose(1, 2))
        scores = (scores * self.scale).masked_fill(~selected_valid[:, None, :], float("-inf"))
        active = selected_valid.any(dim=-1, keepdim=True)
        scores = torch.where(active[:, None, :], scores, 0.0)
        probabilities = scores.softmax(dim=-1).masked_fill(~selected_valid[:, None, :], 0.0)
        pooled = torch.bmm(probabilities, chosen_latent).transpose(0, 1)
        result = torch.bmm(pooled, value_project.transpose(1, 2)).transpose(0, 1)
        return F.linear(result.reshape(-1, self.heads * self.value), self.o_proj_weight)
