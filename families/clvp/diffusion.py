# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference graphs adapted from James Betker's Apache-2.0 TorToiSe."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FP32GroupNorm(nn.GroupNorm):
    """Use explicit group reductions in the ONNX export."""

    def forward(self, x):
        # The instance-normalization lowering diverged from eager execution
        # in the dynamic TensorRT diffusion graphs.
        grouped = x.float().reshape(x.shape[0], self.num_groups, -1)
        centered = grouped - grouped.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = (centered * torch.rsqrt(variance + self.eps)).reshape_as(x)
        affine = normalized * self.weight.float()[None, :, None] + self.bias.float()[None, :, None]
        return affine.to(x.dtype)


class RelativePositionBias(nn.Module):
    def __init__(self, heads, scale):
        super().__init__()
        self.relative_attention_bias = nn.Embedding(32, heads)
        self.scale = scale
        distance = torch.arange(-64, 65)
        magnitude = distance.abs()
        # Beyond 64 all distances of the same sign share the final bucket.
        logarithmic = (8 + 8 * torch.log(magnitude.clamp_min(8) / 8) / math.log(8)).long()
        bucket = torch.where(magnitude < 8, magnitude, logarithmic.clamp_max(15))
        self.register_buffer("buckets", bucket + (distance > 0).long() * 16, persistent=False)

    def forward(self, length):
        position = torch.arange(length, device=self.buckets.device)
        offsets = (position[None, :] - position[:, None]).clamp(-64, 64)
        bias = self.relative_attention_bias(self.buckets[offsets + 64])
        return bias.permute(2, 0, 1) * self.scale


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.head_width = channels // heads
        self.norm = FP32GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)
        self.relative_pos_embeddings = RelativePositionBias(heads, self.head_width**0.5)

    def forward(self, x):
        batch, _, length = x.shape
        packed = self.qkv(self.norm(x)).reshape(batch, self.heads, 3 * self.head_width, length)
        query, key, value = packed.split(self.head_width, dim=2)
        scale = self.head_width**-0.25
        scores = (query.transpose(-1, -2) * scale) @ (key * scale)
        scores = scores + self.relative_pos_embeddings(length)
        projected = value @ scores.softmax(dim=-1).transpose(-1, -2)
        return x + self.proj_out(projected.reshape_as(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.in_layers = nn.Sequential(
            FP32GroupNorm(32, channels), nn.SiLU(), nn.Conv1d(channels, channels, 1)
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(channels, 2 * channels))
        self.out_layers = nn.Sequential(
            FP32GroupNorm(32, channels),
            nn.SiLU(),
            nn.Identity(),
            nn.Conv1d(channels, channels, 3, padding=1),
        )

    def forward(self, x, time):
        value = self.in_layers(x)
        scale, shift = self.emb_layers(time).unsqueeze(-1).chunk(2, dim=1)
        value = self.out_layers[0](value) * (1 + scale) + shift
        return x + self.out_layers[1:](value)


class DiffusionLayer(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.resblk = ResidualBlock(channels)
        self.attn = AttentionBlock(channels, heads)

    def forward(self, x, time):
        return self.attn(self.resblk(x, time))


class AcousticConditioner(nn.Module):
    def __init__(self, channels=1024, heads=16):
        super().__init__()
        self.latent_conditioner = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            *(AttentionBlock(channels, heads) for _ in range(4)),
        )
        self.code_norm = FP32GroupNorm(32, channels)
        self.unconditioned_embedding = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, latents, voice, mel_shape):
        features = self.code_norm(self.latent_conditioner(latents.transpose(1, 2)))
        scale, shift = voice.unsqueeze(-1).chunk(2, dim=1)
        features = features * (1 + scale) + shift
        aligned = F.interpolate(features, size=mel_shape.shape[-1], mode="nearest")
        return aligned, self.unconditioned_embedding.expand_as(aligned)


class Denoiser(nn.Module):
    def __init__(self, channels=1024, heads=16, layers=10):
        super().__init__()
        self.inp_block = nn.Conv1d(100, channels, 3, padding=1)
        self.time_embed = nn.Sequential(
            nn.Linear(channels, channels), nn.SiLU(), nn.Linear(channels, channels)
        )
        self.conditioning_timestep_integrator = nn.ModuleList(
            DiffusionLayer(channels, heads) for _ in range(3)
        )
        self.integrating_conv = nn.Conv1d(2 * channels, channels, 1)
        self.layers = nn.ModuleList(
            [DiffusionLayer(channels, heads) for _ in range(layers)]
            + [ResidualBlock(channels) for _ in range(3)]
        )
        self.out = nn.Sequential(
            FP32GroupNorm(32, channels), nn.SiLU(), nn.Conv1d(channels, 200, 3, padding=1)
        )
        half = channels // 2
        frequencies = torch.exp((-math.log(10000) / half) * torch.arange(half, dtype=torch.float32))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, noisy_mel, step, aligned):
        angle = step[:, None].float() * self.frequencies
        time = self.time_embed(torch.cat((angle.cos(), angle.sin()), dim=1))
        for layer in self.conditioning_timestep_integrator:
            aligned = layer(aligned, time)
        hidden = self.integrating_conv(torch.cat((self.inp_block(noisy_mel), aligned), dim=1))
        for layer in self.layers:
            hidden = layer(hidden, time)
        # DDIM at eta=0 needs only epsilon. The variance output is for DDPM.
        return self.out(hidden)[:, :100]


def load_diffusion(weights):
    conditioner, denoiser = AcousticConditioner(), Denoiser()
    used = set()
    for module in (conditioner, denoiser):
        state = {name: weights[name] for name in module.state_dict()}
        module.load_state_dict(state, strict=True, assign=True)
        used.update(state)
    unused_prefixes = ("code_embedding.", "code_converter.", "contextual_embedder.", "mel_head.")
    unexpected = sorted(
        name for name in weights.keys() - used if not name.startswith(unused_prefixes)
    )
    if unexpected:
        raise ValueError(f"Unexpected TorToiSe diffusion weights: {unexpected}")
    return conditioner.eval(), denoiser.eval()
