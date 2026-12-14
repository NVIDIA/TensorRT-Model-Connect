# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The TorToiSe UnivNet generator, adapted from its Apache-2.0 implementation."""

import torch
from torch import nn
from torch.nn import functional as F


def local_convolution(x, kernel, bias, hop):
    """Contract each mel frame's kernel with neighboring waveform samples."""
    batch, channels, samples = x.shape
    frames = kernel.shape[-1]
    padded = F.pad(x, (1, 1))
    windows = torch.stack([padded[:, :, offset : offset + samples] for offset in range(3)], dim=-1)
    windows = windows.reshape(batch, channels, frames, hop, 3)
    windows = windows.permute(0, 2, 3, 1, 4).reshape(batch, frames, hop, 3 * channels)
    weights = kernel.permute(0, 4, 1, 3, 2).reshape(batch, frames, 3 * channels, 2 * channels)
    result = (windows @ weights).permute(0, 3, 1, 2) + bias.unsqueeze(-1)
    return result.reshape(batch, 2 * channels, samples)


class KernelPredictor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.input_conv = nn.Sequential(nn.Conv1d(100, 64, 5, padding=2), nn.LeakyReLU(0.2))
        self.residual_convs = nn.ModuleList(
            nn.Sequential(
                nn.Identity(),
                nn.Conv1d(64, 64, 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv1d(64, 64, 3, padding=1),
                nn.LeakyReLU(0.2),
            )
            for _ in range(3)
        )
        self.kernel_conv = nn.Conv1d(64, 4 * channels * 2 * channels * 3, 3, padding=1)
        self.bias_conv = nn.Conv1d(64, 4 * 2 * channels, 3, padding=1)

    def forward(self, mel):
        batch, _, frames = mel.shape
        hidden = self.input_conv(mel)
        for block in self.residual_convs:
            hidden = hidden + block(hidden)
        weights = self.kernel_conv(hidden).reshape(
            batch, 4, self.channels, 2 * self.channels, 3, frames
        )
        bias = self.bias_conv(hidden).reshape(batch, 4, 2 * self.channels, frames)
        return weights, bias


class VocoderBlock(nn.Module):
    def __init__(self, channels, stride, hop):
        super().__init__()
        self.hop = hop
        self.channels = channels
        self.kernel_predictor = KernelPredictor(channels)
        self.convt_pre = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(channels, channels, 2 * stride, stride=stride, padding=stride // 2),
        )
        self.conv_blocks = nn.ModuleList(
            nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
                nn.LeakyReLU(0.2),
            )
            for dilation in (1, 3, 9, 27)
        )

    def forward(self, samples, mel):
        samples = self.convt_pre(samples)
        kernels, biases = self.kernel_predictor(mel)
        for index, conv in enumerate(self.conv_blocks):
            result = local_convolution(conv(samples), kernels[:, index], biases[:, index], self.hop)
            gate, values = result.split(self.channels, dim=1)
            samples = samples + gate.sigmoid() * values.tanh()
        return samples


class Vocoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_pre = nn.Conv1d(64, 32, 7, padding=3, padding_mode="reflect")
        self.res_stack = nn.ModuleList(
            VocoderBlock(32, stride, hop) for stride, hop in ((8, 8), (8, 64), (4, 256))
        )
        self.conv_post = nn.Sequential(
            nn.LeakyReLU(0.2), nn.Conv1d(32, 1, 7, padding=3, padding_mode="reflect"), nn.Tanh()
        )

    def forward(self, mel, noise):
        # The official inference path appends ten quiet frames to avoid an
        # abrupt right boundary and trims their samples from the output.
        padded = F.pad(mel, (0, 10), value=-11.5129)
        hidden = self.conv_pre(noise)
        for block in self.res_stack:
            hidden = block(hidden, padded)
        return self.conv_post(hidden)[:, :, :-2560]


def fold_weight(gain, value):
    value = value.float()
    scale = value.abs().amax(dim=(1, 2), keepdim=True)
    if not torch.all(torch.isfinite(scale) & (scale > 0)) or not torch.isfinite(gain).all():
        raise ValueError("Invalid UnivNet weight norm")
    direction = value / scale
    norm = torch.linalg.vector_norm(direction, dim=(1, 2), keepdim=True)
    return (direction / norm) * gain.float()


def load_vocoder(state):
    vocoder = Vocoder()
    folded = {}
    seen = set()
    for name in vocoder.state_dict():
        if name.endswith(".weight"):
            source = name.removesuffix(".weight")
            gain_name, value_name = source + ".weight_g", source + ".weight_v"
            folded[name] = fold_weight(state[gain_name], state[value_name])
            seen.update((gain_name, value_name))
        else:
            folded[name] = state[name].float()
            seen.add(name)
    if state.keys() != seen:
        raise ValueError(f"Unexpected UnivNet generator weights: {sorted(state.keys() - seen)}")
    vocoder.load_state_dict(folded, strict=True, assign=True)
    return vocoder.eval()
