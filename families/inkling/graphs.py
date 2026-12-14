# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native request graphs for the Inkling media and language decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import Router, convolve, norm


class Media(nn.Module):
    def __init__(self, extractor, bins, towers):
        super().__init__()
        self.towers = towers
        self.hop = extractor.hop_length
        fft = extractor.n_fft
        offset = (fft - extractor.window_size) // 2
        window = F.pad(extractor.window, (offset, fft - extractor.window_size - offset))
        n = torch.arange(fft, dtype=torch.float64)
        angle = -2 * torch.pi / fft * torch.arange(fft // 2 + 1, dtype=torch.float64)[:, None] * n
        self.register_buffer("basis", (torch.cat((angle.cos(), angle.sin()), dim=0) * window).float()[:, None])
        self.register_buffer("mel", extractor.mel_filters.float())
        self.register_buffer("bins", bins.float())

    def forward(self, padded_wave, patches):
        spectrum = F.conv1d(padded_wave, self.basis, stride=self.hop)
        real, imaginary = spectrum.chunk(2, dim=1)
        magnitude = (real.square() + imaginary.square()).clamp_min(1e-10).sqrt()
        mel = torch.matmul(self.mel, magnitude).clamp_min(1e-10).log10().transpose(1, 2)
        code = (mel.unsqueeze(-1) - self.bins).abs().argmin(-1).to(torch.int32)
        audio, image = self.towers(code, patches)
        return audio[0].to(torch.bfloat16), image[:, 0].to(torch.bfloat16)


class Attention(nn.Module):
    def __init__(self, config, *, local):
        super().__init__()
        self.local = local
        self.heads = config.swa_num_attention_heads if local else config.num_attention_heads
        self.kv_heads = config.swa_num_key_value_heads if local else config.num_key_value_heads
        self.dim = config.swa_head_dim if local else config.head_dim
        self.extent = config.sliding_window_size if local else config.rel_extent
        self.log_floor = config.log_scaling_n_floor
        self.log_alpha = config.log_scaling_alpha
        self.d_rel = config.d_rel
        self.keep = config.conv_kernel_size - 1
        self.epsilon = config.rms_norm_eps

    def forward(
        self, hidden, q_pos, k_pos, past_key, past_value, k_history, v_history, attn_history,
        valid_keys, input_norm, q_weight, k_weight, v_weight, r_weight, out_weight, q_norm,
        k_norm, relative, k_conv, v_conv, attn_conv,
    ):
        x = norm(hidden, input_norm, self.epsilon)
        q = F.linear(x, q_weight.float()).reshape(-1, self.heads, self.dim)
        k, next_k_conv = convolve(F.linear(x, k_weight.float()), k_conv.float(), self.keep, k_history)
        v, next_v_conv = convolve(F.linear(x, v_weight.float()), v_conv.float(), self.keep, v_history)
        q = norm(q, q_norm, self.epsilon).transpose(0, 1)
        k = norm(k.reshape(-1, self.kv_heads, self.dim), k_norm, self.epsilon)
        v = v.reshape(-1, self.kv_heads, self.dim)
        k = torch.cat((past_key, k), dim=0)
        v = torch.cat((past_value, v), dim=0)
        r = F.linear(x, r_weight.float()).reshape(-1, self.heads, self.d_rel)
        bank = (r @ relative.float()).transpose(0, 1)
        distance = q_pos[:, None] - k_pos[None, :]
        indices = distance.clamp(0, self.extent - 1).long().unsqueeze(0).expand(self.heads, -1, -1)
        bias = bank.gather(-1, indices).masked_fill((distance < 0) | (distance >= self.extent), 0.0)
        if not self.local and self.log_floor is not None:
            temperature = 1 + self.log_alpha * ((q_pos.float() + 1) / self.log_floor).clamp(min=1).log()
            q = q * temperature[None, :, None]
            bias = bias * temperature[None, :, None]

        groups = self.heads // self.kv_heads
        expanded_key = k.repeat_interleave(groups, dim=1).transpose(0, 1)
        expanded_value = v.repeat_interleave(groups, dim=1).transpose(0, 1)
        scores = torch.bmm(q, expanded_key.transpose(-1, -2)) / self.dim + bias
        valid = (distance >= 0) & (valid_keys[None] != 0)
        if self.local:
            valid = valid & (distance < self.extent)
        scores = scores.masked_fill(~valid, float("-inf"))
        values = torch.bmm(scores.softmax(-1), expanded_value).transpose(0, 1)
        out = F.linear(values.reshape(-1, self.heads * self.dim), out_weight.float())
        out, next_attn_conv = convolve(out, attn_conv.float(), self.keep, attn_history)
        return (hidden.float() + out).to(hidden.dtype), k, v, next_k_conv, next_v_conv, next_attn_conv


class FeedForward(nn.Module):
    """Routed and dense SiLU MLPs both use interleaved gate/up rows."""

    def forward(self, x, packed, down):
        paired = F.linear(x.float(), packed.float())
        activation = F.silu(paired[..., ::2]) * paired[..., 1::2]
        return F.linear(activation, down.float())


class Dense(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.epsilon = config.rms_norm_eps
        self.keep = config.conv_kernel_size - 1
        self.mlp = FeedForward()

    def forward(self, hidden, weight, packed, down, scale, conv, history):
        x = norm(hidden, weight, self.epsilon)
        out, history = convolve(self.mlp(x, packed, down) * scale.float(), conv.float(), self.keep, history)
        return (hidden.float() + out).to(hidden.dtype), history


class Route(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = Router(config)
        self.epsilon = config.rms_norm_eps

    def forward(self, hidden, weight, gate, correction, global_scale, packed, down):
        x = norm(hidden, weight, self.epsilon)
        selected, probabilities, shared_prob = self.router(x, gate, correction, global_scale)
        both = torch.matmul(x, packed.float().transpose(-1, -2))
        fused = F.silu(both[..., ::2]) * both[..., 1::2] * shared_prob.T[..., None]
        shared_output = torch.bmm(fused, down.float().transpose(-1, -2)).sum(0)
        return x, selected, probabilities, shared_output


class Residual(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.keep = kernel_size - 1

    def forward(self, hidden, routed, shared, weight, history):
        y, history = convolve(routed + shared, weight.float(), self.keep, history)
        return (hidden.float() + y).to(hidden.dtype), history


class Embed(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, values, weight):
        return norm(values, weight, self.epsilon).to(values.dtype)


class Head(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.epsilon = config.rms_norm_eps
        self.width = config.logits_mup_width_multiplier
        self.vocab = config.unpadded_vocab_size

    def forward(self, hidden, weight, unembed):
        y = norm(hidden, weight, self.epsilon)
        return F.linear(y, unembed.float())[:, :self.vocab] / self.width
