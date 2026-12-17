# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer graphs used with the runtime's compressed cache and checkpoint weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rms(x, weight, epsilon):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight.float()


def linear(x, weight):
    return F.linear(x.float(), weight.float())


def rotary(value, cosine, sine, interleaved):
    if interleaved:
        left, right = value[..., ::2], value[..., 1::2]
    else:
        left, right = value.chunk(2, dim=-1)
    return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1)


class Projection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_attention_heads
        self.rope = config.qk_rope_head_dim
        self.nope = config.qk_nope_head_dim
        self.rank = config.kv_lora_rank
        self.index_heads = config.index_n_heads
        self.index_dim = config.index_head_dim
        self.epsilon = config.rms_norm_eps

    def forward(
        self, hidden, cos, sin, norm, q_a, q_a_norm, q_b, kv_a, kv_norm,
        ix_q, ix_k, ix_norm, ix_bias, ix_weight,
    ):
        x = rms(hidden, norm, self.epsilon)
        query = rms(linear(x, q_a), q_a_norm, self.epsilon)
        content_q, rope_q = linear(query, q_b).reshape(-1, self.heads, self.nope + self.rope).split(
            (self.nope, self.rope), dim=-1
        )
        rope_q = rotary(rope_q, cos[:, None], sin[:, None], True)
        latent, position = linear(x, kv_a).split((self.rank, self.rope), dim=-1)
        latent = rms(latent, kv_norm, self.epsilon)
        rope_k = rotary(position, cos, sin, True)

        index_query = linear(query, ix_q).reshape(-1, self.index_heads, self.index_dim)
        index_key = F.layer_norm(linear(x, ix_k), (self.index_dim,), ix_norm.float(), ix_bias.float(), 1e-6)
        q_rot, q_rest = index_query.split((self.rope, self.index_dim - self.rope), dim=-1)
        k_rot, k_rest = index_key.split((self.rope, self.index_dim - self.rope), dim=-1)
        index_query = torch.cat((rotary(q_rot, cos[:, None], sin[:, None], False), q_rest), dim=-1)
        index_key = torch.cat((rotary(k_rot, cos, sin, False), k_rest), dim=-1)
        coefficients = linear(x, ix_weight) * self.index_heads ** -0.5
        return content_q, rope_q, latent, rope_k, index_query, index_key, coefficients


class Attention(nn.Module):
    def __init__(self, config, *, sparse):
        super().__init__()
        self.heads = config.num_attention_heads
        self.nope = config.qk_nope_head_dim
        self.value = config.v_head_dim
        self.rank = config.kv_lora_rank
        self.topk = config.index_topk
        self.index_scale = config.index_head_dim ** -0.5
        self.sparse = sparse
        self.scale = (self.nope + config.qk_rope_head_dim) ** -0.5
        params = config.rope_parameters
        factor = params.get("factor", 1)
        if params.get("rope_type", "default") != "default" and factor > 1:
            self.scale *= (1 + 0.1 * params.get("mscale_all_dim", 0) * math.log(factor)) ** 2

    def forward(
        self, hidden, content_q, rope_q, latent, rope_k, valid_mask, kv_b, output,
        ix_q=None, ix_k=None, coefficient=None,
    ):
        valid = valid_mask != 0
        k_projection, v_projection = kv_b.float().reshape(
            self.heads, self.nope + self.value, self.rank,
        ).split((self.nope, self.value), dim=1)
        absorbed = torch.bmm(content_q.transpose(0, 1), k_projection).transpose(0, 1)
        if self.sparse:
            relevance = torch.matmul(ix_q, ix_k.T).relu() * self.index_scale
            relevance = torch.bmm(coefficient.unsqueeze(1), relevance).squeeze(1)
            indices = relevance.masked_fill(~valid, float("-inf")).topk(self.topk, dim=-1).indices
            valid = valid.gather(-1, indices)
            selected_latent = latent[indices]
            selected_rope = rope_k[indices]
            scores = torch.bmm(absorbed, selected_latent.transpose(1, 2))
            scores = scores + torch.bmm(rope_q, selected_rope.transpose(1, 2))
        else:
            selected_latent = latent
            scores = (absorbed @ latent.T) + (rope_q @ rope_k.T)
        scores = (scores * self.scale).masked_fill(~valid[:, None], float("-inf"))
        p = scores.softmax(-1).masked_fill(~valid[:, None], 0.0)
        pooled = (torch.bmm(p, selected_latent) if self.sparse else p @ selected_latent).transpose(0, 1)
        attended = torch.bmm(pooled, v_projection.transpose(1, 2)).transpose(0, 1)
        projected = linear(attended.reshape(-1, self.heads * self.value), output).to(hidden.dtype)
        return hidden + projected


class FeedForward(nn.Module):
    def forward(self, hidden, gate, up, down):
        x = F.silu(linear(hidden, gate)) * linear(hidden, up)
        return linear(x, down).to(hidden.dtype)


class DenseBlock(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon
        self.mlp = FeedForward()

    def forward(self, hidden, norm, gate, up, down):
        x = rms(hidden, norm, self.epsilon).to(hidden.dtype)
        return hidden + self.mlp(x, gate, up, down)


class RoutedBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.groups = config.n_group
        self.top_groups = config.topk_group
        self.experts = config.n_routed_experts
        self.topk = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor
        self.normalize = config.norm_topk_prob
        self.epsilon = config.rms_norm_eps
        self.mlp = FeedForward()

    def forward(self, hidden, norm, router, bias, gate, up, down):
        x = rms(hidden, norm, self.epsilon).to(hidden.dtype)
        scores = linear(x, router).sigmoid()
        choice = scores + bias.float()
        grouped = choice.reshape(-1, self.groups, self.experts // self.groups)
        group_scores = grouped.topk(2, dim=-1).values.sum(-1)
        selected = group_scores.topk(self.top_groups, dim=-1).indices
        group_ids = torch.arange(self.groups, device=hidden.device)
        keep = (selected[:, :, None] == group_ids).any(1)
        choice = grouped.masked_fill(~keep[:, :, None], float("-inf")).flatten(1)
        indices = choice.topk(self.topk, dim=-1).indices
        probabilities = scores.gather(-1, indices)
        if self.normalize:
            probabilities = probabilities / (probabilities.sum(-1, keepdim=True) + 1e-20)
        return x, indices.to(torch.int32), probabilities * self.scale, self.mlp(x, gate, up, down)


class Head(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, hidden, norm, weight):
        return linear(rms(hidden, norm, self.epsilon).to(hidden.dtype), weight)
