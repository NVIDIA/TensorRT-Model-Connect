# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the audio and image conditioning graphs from Inkling tensors."""

import torch
import torch.nn.functional as F


class Conditioning(torch.nn.Module):
    """Project discrete mel frames and temporal image patches to language width."""

    def __init__(self, weights, audio_bins, audio_codes, folds, norm_eps):
        super().__init__()
        if len(norm_eps) != len(folds) + 1 or not folds:
            raise ValueError("invalid Inkling tower configuration")
        self.folds = tuple(folds)
        self.norm_eps = norm_eps
        self.register_buffer(
            "audio_offsets", torch.arange(audio_bins, dtype=torch.int32) * audio_codes
        )
        for name, value in weights.items():
            self.register_buffer(name.replace(".", "_"), value)

    @staticmethod
    def rms(value, gamma, eps):
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps) * gamma

    def forward(self, audio_codes, patches):
        audio = self.model_audio_encoder_weight[(audio_codes + self.audio_offsets).long()].sum(
            dim=-2
        )
        audio = self.rms(audio, self.model_audio_final_norm_weight, self.norm_eps[0])
        vision = patches
        for layer, (temporal, spatial) in enumerate(self.folds):
            batch, length, height, width, channels = vision.shape
            shape = (batch, length // temporal, height // spatial, width // spatial)
            vision = vision.reshape(
                batch, shape[1], temporal, shape[2], spatial, shape[3], spatial, channels
            )
            vision = vision.permute(0, 1, 3, 5, 2, 4, 6, 7)
            vision = vision.reshape(*shape, channels * temporal * spatial**2)
            vision = F.linear(vision, getattr(self, f"model_visual_layers_linear_{layer}_weight"))
            if layer + 1 < len(self.folds):
                scale = getattr(self, f"model_visual_layers_norm_{layer}_weight")
                vision = F.gelu(self.rms(vision, scale, self.norm_eps[layer + 1]))
        vision = self.rms(vision, self.model_visual_final_norm_weight, self.norm_eps[-1])
        return audio, vision.reshape(vision.shape[0], 1, -1)
