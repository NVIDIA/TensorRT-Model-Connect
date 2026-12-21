# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only entry points for Kandinsky 3's three serialized FP32 engines."""

import torch


class TextEncoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        context = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=False
        )[0]
        # UNet uses the unmasked mean in its time-conditioning attention.
        # Masking only the cross-attention keys would leave padding in this mean.
        return context * attention_mask.unsqueeze(-1)


class Denoiser(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, latents, timestep, context, attention_mask):
        return self.unet(
            latents,
            timestep,
            encoder_hidden_states=context,
            encoder_attention_mask=attention_mask,
            return_dict=False,
        )[0]


class Decoder(torch.nn.Module):
    def __init__(self, movq):
        super().__init__()
        self.post_quant_conv = movq.post_quant_conv
        self.decoder = movq.decoder

    def forward(self, latents):
        # Kandinsky3Pipeline's force_not_quantize path uses the original
        # latents for spatial normalization in addition to the projection.
        return self.decoder(self.post_quant_conv(latents), latents)
