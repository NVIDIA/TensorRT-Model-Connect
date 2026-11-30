# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-profile mathematical component graphs for Cosmos Predict2."""

import torch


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


class Denoiser(torch.nn.Module):
    def __init__(self, module, height, width, fps):
        super().__init__()
        self.module = module
        self.fps = fps
        self.register_buffer("padding", torch.zeros(1, 1, height, width))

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
