# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-profile mathematical component graphs for Cosmos Predict2."""

import torch
from torch.nn import functional as F


class Precision(torch.nn.Module):
    """Run a component in ``dtype`` behind float32 inputs and outputs."""

    def __init__(self, module, dtype):
        super().__init__()
        self.module = module
        self.dtype = dtype

    def forward(self, *inputs):
        inputs = tuple(x.to(self.dtype) if x.is_floating_point() else x for x in inputs)
        outputs = self.module(*inputs)
        if isinstance(outputs, tuple):
            return tuple(output.float() for output in outputs)
        return outputs.float()


class TextEncoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, input_ids, attention_mask):
        hidden = self.module(input_ids, attention_mask=attention_mask, return_dict=False)[0]
        return hidden * attention_mask[..., None].to(hidden.dtype)


class VideoEncoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, pixels):
        posterior = self.module.encode(pixels, return_dict=False)[0]
        return posterior.mean, posterior.std


class VideoDecoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        # Explicit fixed-profile attention dimensions avoid inferred reshapes
        # being folded incorrectly by the legacy ONNX exporter during cached
        # causal decoding. All original weights and spatial attention remain.
        for index, attention in enumerate(self.module.decoder.mid_block.attentions):
            self.module.decoder.mid_block.attentions[index] = SpatialAttention(attention)
        # At the checkpoint's exact integer 2x scale, nearest-exact assigns
        # each source sample to a 2x2 output block. Express that operation
        # directly instead of depending on an exporter-specific resize op.
        for parent in self.module.decoder.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Upsample):
                    if child.mode != "nearest-exact" or tuple(child.scale_factor) != (2.0, 2.0):
                        raise ValueError("Unexpected Cosmos Predict2 VAE interpolation")
                    setattr(parent, name, SpatialRepeat())

    def forward(self, latents):
        return self.module.decode(latents, return_dict=False)[0]


class SpatialRepeat(torch.nn.Module):
    def forward(self, x):
        return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


class SpatialAttention(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.norm = module.norm
        self.to_qkv = module.to_qkv
        self.proj = module.proj

    def forward(self, x):
        batch, channels, time, height, width = (int(value) for value in x.shape)
        spatial = x.permute(0, 2, 1, 3, 4).reshape(batch * time, channels, height, width)
        qkv = self.to_qkv(self.norm(spatial))
        qkv = qkv.reshape(batch * time, 1, channels * 3, height * width)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        query, key, value = qkv.split(channels, dim=-1)
        result = F.scaled_dot_product_attention(query, key, value)
        result = result.squeeze(1).permute(0, 2, 1).reshape(batch * time, channels, height, width)
        result = self.proj(result).reshape(batch, time, channels, height, width)
        return result.permute(0, 2, 1, 3, 4) + x


class Denoiser(torch.nn.Module):
    def __init__(self, module, height, width, fps):
        super().__init__()
        self.module = module
        self.fps = fps
        self.register_buffer("padding", torch.zeros(1, 1, height, width, dtype=module.dtype))

    def forward(self, hidden_states, timestep, encoder_hidden_states, condition_mask):
        return self.module(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            condition_mask=condition_mask,
            padding_mask=self.padding,
            fps=self.fps,
            return_dict=False,
        )[0]
