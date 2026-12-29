# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlowLM and Mimi decoder graphs in the published MLX checkpoint layout."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def timestep_normalize(values, gain):
    values = values.float()
    centered = values - values.mean(dim=-1, keepdim=True)
    variance = centered.square().sum(dim=-1, keepdim=True) / (gain.numel() - 1)
    return values * (gain.float() * torch.rsqrt(variance + 1e-5))


def causal_mask(positions, context):
    distance = positions[:, None] - positions[None, :]
    allowed = distance >= 0
    if context is not None:
        allowed = allowed & (distance < context)
    return torch.where(allowed, 0.0, -1e9)[None, None, :, :]


class _Graph(nn.Module):
    def __init__(self, weights, dtype=torch.float32):
        super().__init__()
        # Work type of the plan; the engine inputs and outputs stay float32.
        self.work_dtype = dtype
        self.names = {}
        for index, (name, value) in enumerate(weights.items()):
            slot = f"weight_{index}"
            self.register_buffer(slot, value.float().to(dtype).contiguous())
            self.names[name] = slot

    def weight(self, name):
        return getattr(self, self.names[name])

    def linear(self, x, name):
        return F.linear(x, self.weight(name + ".weight"), self.bias(name))

    def bias(self, name):
        name += ".bias"
        return self.weight(name) if name in self.names else None

    def norm(self, x, name, width, eps=1e-5):
        return F.layer_norm(x, (width,), self.weight(name + ".weight"), self.bias(name), eps)

    def transformer(self, x, prefix, width, layers, heads, *, context=None, mimi=False):
        length = x.shape[1]
        head_dim = width // heads
        positions = torch.arange(length, device=x.device)
        log_frequency = -math.log(10000.0) / (head_dim // 2)
        half = torch.arange(head_dim // 2, dtype=torch.float32, device=x.device)
        angles = positions.float()[:, None] * (half * log_frequency).exp()[None, :]
        # RoPE angles are computed in float32, then rounded once to the work type.
        cos = angles.cos()[None, None].to(x.dtype)
        sin = angles.sin()[None, None].to(x.dtype)
        mask = causal_mask(positions, context).to(x.dtype)

        def rotate(tensor):
            pairs = tensor.reshape(1, heads, length, head_dim // 2, 2)
            real, imag = pairs[..., 0], pairs[..., 1]
            return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2)

        for index in range(layers):
            layer = f"{prefix}.layers.{index}"
            projected = self.linear(
                self.norm(x, layer + ".norm1", width), layer + ".self_attn.in_proj"
            )
            query, key, value = [
                part.reshape(1, length, heads, head_dim).transpose(1, 2)
                for part in projected.chunk(3, dim=-1)
            ]
            scores = (rotate(query) * (head_dim**-0.5)) @ rotate(key).transpose(-1, -2)
            attention = ((scores + mask).softmax(-1) @ value).transpose(1, 2)
            attention = self.linear(
                attention.reshape(1, length, width), layer + ".self_attn.out_proj"
            )
            if mimi:
                attention = attention * self.weight(layer + ".layer_scale_1.scale")
            x = x + attention
            feedforward = layer + ".gating" if mimi else layer
            hidden = self.linear(self.norm(x, layer + ".norm2", width), feedforward + ".linear1")
            hidden = F.gelu(hidden, approximate="tanh" if mimi else "none")
            hidden = self.linear(hidden, feedforward + ".linear2")
            if mimi:
                hidden = hidden * self.weight(layer + ".layer_scale_2.scale")
            x = x + hidden
        return x


class Backbone(_Graph):
    def forward(self, embeddings):
        x = self.transformer(embeddings.to(self.work_dtype), "flow_lm.transformer", 1024, 6, 16)
        last = self.norm(x[:, -1, :], "flow_lm.out_norm", 1024)
        return last.float(), self.linear(last, "flow_lm.out_eos").float()


class Flow(_Graph):
    def forward(self, noise, condition):
        prefix = "flow_lm.flow_net"
        x = self.linear(noise, prefix + ".input_proj")
        cond = self.linear(condition, prefix + ".cond_embed")
        times = []
        for index, time in enumerate((0.0, 1.0)):
            step = f"{prefix}.time_embed.{index}"
            angle = self.weight(step + ".freqs") * time
            embedding = torch.cat((angle.cos(), angle.sin()), -1).reshape(1, -1)
            embedding = self.linear(
                F.silu(self.linear(embedding, step + ".mlp.0")), step + ".mlp.2"
            )
            times.append(timestep_normalize(embedding, self.weight(step + ".mlp.3.alpha")))
        cond = F.silu(cond + (times[0] + times[1]) / 2)
        for index in range(6):
            block = f"{prefix}.res_blocks.{index}"
            shift, scale, gate = self.linear(cond, block + ".adaLN_modulation.1").chunk(3, -1)
            modulated = self.norm(x, block + ".in_ln", 512, 1e-6) * (1 + scale) + shift
            hidden = self.linear(F.silu(self.linear(modulated, block + ".mlp.0")), block + ".mlp.2")
            x = x + gate * hidden
        final = prefix + ".final_layer"
        shift, scale = self.linear(cond, final + ".adaLN_modulation.1").chunk(2, -1)
        x = F.layer_norm(x, (512,), eps=1e-6) * (1 + scale) + shift
        latent = noise + self.linear(x, final + ".linear")
        return latent, self.linear(latent, "flow_lm.input_linear")


class Codec(_Graph):
    def conv(self, x, name):
        weight = self.weight(name + ".weight").transpose(1, 2)
        return F.conv1d(F.pad(x, (weight.shape[-1] - 1, 0)), weight, self.bias(name))

    def upsample(self, x, name, stride, groups=1):
        mlx_weight = self.weight(name + ".weight")
        weight = mlx_weight.transpose(1, 2) if groups > 1 else mlx_weight.permute(2, 0, 1)
        expanded = F.conv_transpose1d(x, weight, self.bias(name), stride=stride, groups=groups)
        return expanded[..., :-stride]

    def forward(self, latents):
        x = latents.to(self.work_dtype)
        x = x * self.weight("flow_lm.emb_std") + self.weight("flow_lm.emb_mean")
        quantizer = self.weight("mimi.quantizer.output_proj.weight").transpose(1, 2)
        x = F.conv1d(x.transpose(1, 2), quantizer)
        x = self.upsample(x, "mimi.upsample.convtr.convtr.convtr", 16, 512)
        x = self.transformer(
            x.transpose(1, 2),
            "mimi.decoder_transformer.transformer",
            512,
            2,
            8,
            context=250,
            mimi=True,
        ).transpose(1, 2)
        prefix = "mimi.decoder"
        x = self.conv(x, prefix + ".init_conv1d.conv.conv")
        for index, ratio in enumerate((6, 5, 4)):
            layer = f"{prefix}.layers.{index}"
            x = self.upsample(F.elu(x), layer + ".upsample.convtr.convtr", ratio)
            block = layer + ".residuals.0.block"
            residual = self.conv(F.elu(x), block + ".0.conv.conv")
            x = x + self.conv(F.elu(residual), block + ".1.conv.conv")
        return self.conv(F.elu(x), prefix + ".final_conv1d.conv.conv").float()
