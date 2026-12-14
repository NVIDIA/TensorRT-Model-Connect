# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the original X-Codec2 single-codebook decoder as FP32 operations."""

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

HIDDEN = 1024
HEADS = 16
HEAD_DIM = 64
LAYERS = 12
FFT_SIZE = 1280
HOP = 320
CODEBOOK_SIZE = 65536
EPS = 1e-6


def _inverse_spectrum():
    frequencies = torch.arange(FFT_SIZE // 2 + 1, dtype=torch.float64)
    samples = torch.arange(FFT_SIZE, dtype=torch.float64)
    angle = (2 * torch.pi / FFT_SIZE) * frequencies[:, None] * samples
    scale = torch.full((frequencies.numel(), 1), 2.0 / FFT_SIZE, dtype=torch.float64)
    scale[0] /= 2
    scale[-1] /= 2
    return (angle.cos() * scale).float(), (-angle.sin() * scale).float()


class Decoder(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.weights = {}
        with safe_open(checkpoint, framework="pt", device="cpu") as data:
            for name in data.keys():
                if name.startswith(
                    (
                        "generator.backbone.",
                        "generator.head.",
                        "fc_post_a.",
                        "generator.quantizer.project_out.",
                    )
                ):
                    self.weights[name] = data.get_tensor(name).float()
        codes = torch.arange(CODEBOOK_SIZE, dtype=torch.int32)[:, None]
        basis = 4 ** torch.arange(8, dtype=torch.int32)
        self.codebook = ((codes // basis) % 4).float() / 2 - 1
        angle = torch.arange(HEADS, dtype=torch.float32)[:, None] * (
            10000.0 ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
        )
        # The original decoder indexes rotary positions by head, not by frame.
        self.rope_cos = angle.cos()[None, :, None, :]
        self.rope_sin = angle.sin()[None, :, None, :]
        self.inverse_real, self.inverse_imag = _inverse_spectrum()

    def _linear(self, x, name, bias=True):
        return F.linear(
            x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"] if bias else None
        )

    def _conv(self, x, name, padding):
        return F.conv1d(
            x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"], padding=padding
        )

    def _residual(self, x, name):
        hidden = x
        for index in (1, 2):
            normalizer = f"{name}.norm{index}"
            hidden = F.group_norm(
                hidden,
                32,
                self.weights[f"{normalizer}.weight"],
                self.weights[f"{normalizer}.bias"],
                EPS,
            )
            hidden = self._conv(F.silu(hidden), f"{name}.conv{index}", 1)
        return x + hidden

    def _rms(self, x, name):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
            * self.weights[f"{name}.weight"]
        )

    def _rotate(self, x):
        pairs = x.reshape(1, HEADS, -1, HEAD_DIM // 2, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
        return torch.stack(
            (
                real * self.rope_cos - imag * self.rope_sin,
                real * self.rope_sin + imag * self.rope_cos,
            ),
            dim=-1,
        ).flatten(-2)

    def _block(self, x, name):
        normalized = self._rms(x, f"{name}.att_norm")
        projections = self._linear(normalized, f"{name}.att.c_attn", bias=False).chunk(3, -1)
        query, key, value = (
            tensor.reshape(1, -1, HEADS, HEAD_DIM).transpose(1, 2) for tensor in projections
        )
        scores = self._rotate(query) @ self._rotate(key).transpose(-1, -2) / 8.0
        attention = (scores.softmax(dim=-1) @ value).transpose(1, 2).reshape(1, -1, HIDDEN)
        x = x + self._linear(attention, f"{name}.att.c_proj", bias=False)
        normalized = self._rms(x, f"{name}.ffn_norm")
        expanded = self._linear(normalized, f"{name}.mlp.fc1", bias=False)
        return x + self._linear(F.silu(expanded), f"{name}.mlp.fc2", bias=False)

    @staticmethod
    def _overlap_add(frames):
        bands = frames.split(HOP, dim=-1)
        result = F.pad(bands[0], (0, 0, 0, 3))
        for offset, band in enumerate(bands[1:], 1):
            result = result + F.pad(band, (0, 0, offset, 3 - offset))
        trim = (FFT_SIZE - HOP) // 2
        return result.flatten(1)[:, trim:-trim]

    def _waveform(self, x):
        magnitude, phase = self._linear(x, "generator.head.out").chunk(2, -1)
        magnitude = magnitude.exp().clamp(max=100)
        frames = (magnitude * phase.cos()) @ self.inverse_real + (
            magnitude * phase.sin()
        ) @ self.inverse_imag
        window = self.weights["generator.head.istft.window"]
        envelope = self._overlap_add(window.square().expand_as(frames)).clamp(min=1e-11)
        return self._overlap_add(frames * window) / envelope

    def forward(self, codes):
        latent = self._linear(F.embedding(codes, self.codebook), "generator.quantizer.project_out")
        x = self._linear(latent, "fc_post_a").transpose(1, 2)
        x = self._conv(x, "generator.backbone.embed", 3)
        for index in range(2):
            x = self._residual(x, f"generator.backbone.prior_net.{index}")
        x = x.transpose(1, 2)
        for index in range(LAYERS):
            x = self._block(x, f"generator.backbone.transformers.{index}")
        x = x.transpose(1, 2)
        for index in range(2):
            x = self._residual(x, f"generator.backbone.post_net.{index}")
        name = "generator.backbone.final_layer_norm"
        x = F.layer_norm(
            x.transpose(1, 2),
            (HIDDEN,),
            self.weights[f"{name}.weight"],
            self.weights[f"{name}.bias"],
            EPS,
        )
        return self._waveform(x)
