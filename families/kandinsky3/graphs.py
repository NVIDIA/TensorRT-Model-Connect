# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only entry points for Kandinsky 3's three serialized engines.

Engine inputs and outputs are FP32 in every precision. In fp16 builds the UNet and MoVQ
compute in fp16 with FP32 GroupNorm statistics; the T5 encoder keeps its FP32 graph.
"""

import torch


class GroupNormFP32(torch.nn.Module):
    """GroupNorm of an fp16 graph with FP32 statistics and affine parameters."""

    def __init__(self, norm):
        super().__init__()
        self.num_groups, self.eps = norm.num_groups, norm.eps
        for name in ("weight", "bias"):
            value = getattr(norm, name)
            self.register_buffer(name, None if value is None else value.detach().float())

    def forward(self, x):
        return torch.nn.functional.group_norm(
            x.float(), self.num_groups, self.weight, self.bias, self.eps
        ).to(x.dtype)


def to_work_type(model, dtype):
    """Run ``model`` in ``dtype``; below FP32 every GroupNorm keeps FP32 statistics."""
    if dtype != torch.float32:
        model.to(dtype)
        for module in list(model.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, torch.nn.GroupNorm):
                    setattr(module, name, GroupNormFP32(child))
    return model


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
    def __init__(self, unet, dtype=torch.float32):
        super().__init__()
        self.unet, self.dtype = to_work_type(unet, dtype), dtype

    def forward(self, latents, timestep, context, attention_mask):
        return self.unet(
            latents.to(self.dtype),
            timestep,
            encoder_hidden_states=context.to(self.dtype),
            encoder_attention_mask=attention_mask,
            return_dict=False,
        )[0].to(torch.float32)


class Decoder(torch.nn.Module):
    def __init__(self, movq, dtype=torch.float32):
        super().__init__()
        movq = to_work_type(movq, dtype)
        self.post_quant_conv = movq.post_quant_conv
        self.decoder = movq.decoder
        self.dtype = dtype

    def forward(self, latents):
        latents = latents.to(self.dtype)
        # Kandinsky3Pipeline's force_not_quantize path uses the original
        # latents for spatial normalization in addition to the projection.
        return self.decoder(self.post_quant_conv(latents), latents).to(torch.float32)
