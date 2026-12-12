# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor boundaries for the fixed-profile Helios component graphs."""

import torch


class TextGraph(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        context = self.encoder(input_ids, attention_mask=attention_mask, return_dict=False)[0]
        return torch.where(attention_mask[..., None].bool(), context.float(), 0.0)


class SpatialAttention(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.norm = original.norm
        self.to_qkv = original.to_qkv
        self.proj = original.proj

    def forward(self, video):
        batch, channels, frames, height, width = video.shape
        pixels = video.transpose(1, 2).reshape(batch * frames, channels, height, width)
        query, key, value = self.to_qkv(self.norm(pixels)).flatten(2).chunk(3, dim=1)
        # Keep the spatial scores and probability accumulation in FP32.
        scores = torch.bmm(query.transpose(1, 2) * (channels**-0.5), key)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.bmm(value, weights.transpose(1, 2)).reshape(pixels.shape)
        output = self.proj(attended).reshape(batch, frames, channels, height, width)
        return video + output.transpose(1, 2)


def _replace_spatial_attention(mid_block):
    for index, attention in enumerate(mid_block.attentions):
        mid_block.attentions[index] = SpatialAttention(attention)


class VideoEncoderGraph(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        _replace_spatial_attention(vae.encoder.mid_block)

    def forward(self, pixels):
        posterior = self.vae.encode(pixels, return_dict=False)[0]
        return posterior.mean, posterior.std


class VideoDecoderGraph(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        _replace_spatial_attention(vae.decoder.mid_block)

    def forward(self, latents):
        return self.vae.decode(latents, return_dict=False)[0]


class DenoiserGraph(torch.nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer
        self.register_buffer("long_indices", torch.arange(1, 17)[None])
        self.register_buffer("mid_indices", torch.arange(17, 19)[None])
        self.register_buffer("short_indices", torch.tensor([[0, 19]]))
        self.register_buffer("generation_indices", torch.arange(20, 29)[None])

    def forward(self, latents, timestep, context, short, mid, long):
        dtype = self.transformer.patch_embedding.weight.dtype
        return self.transformer(
            hidden_states=latents.to(dtype),
            timestep=timestep,
            encoder_hidden_states=context.to(dtype),
            indices_hidden_states=self.generation_indices,
            indices_latents_history_short=self.short_indices,
            indices_latents_history_mid=self.mid_indices,
            indices_latents_history_long=self.long_indices,
            latents_history_short=short.to(dtype),
            latents_history_mid=mid.to(dtype),
            latents_history_long=long.to(dtype),
            return_dict=False,
        )[0].float()
