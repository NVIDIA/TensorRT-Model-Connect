# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""bf16 components run in bf16 behind fp32 engine inputs and outputs."""

from types import SimpleNamespace

import pytest
import torch

from families.cogview3_plus.graph import DecodeGraph, DenoisingGraph, TextGraph


class _Text(torch.nn.Module):
    dtype = torch.bfloat16

    def forward(self, input_ids, return_dict):
        state = torch.ones((1, input_ids.shape[1], 4), dtype=self.dtype)
        return SimpleNamespace(last_hidden_state=state)


class _Transformer(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.seen = []

    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        self.seen = [
            hidden_states.dtype,
            encoder_hidden_states.dtype,
            kwargs["original_size"].dtype,
        ]
        return (hidden_states * 2,)


class _Vae(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.config = SimpleNamespace(scaling_factor=0.5)
        self.seen = None

    def decode(self, latents, return_dict):
        self.seen = latents.dtype
        return (latents[:, :3],)


def test_text_conditioning_is_fp32():
    out = TextGraph(_Text())(torch.ones((1, 3), dtype=torch.int32))
    assert out.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_denoiser_runs_in_model_type_with_fp32_prediction(dtype):
    model = _Transformer(dtype)
    out = DenoisingGraph(model)(
        torch.zeros((1, 16, 2, 2)), torch.zeros((1, 3, 4)), torch.ones((1,), dtype=torch.int32)
    )
    assert model.seen == [dtype] * 3
    assert out.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_decoder_runs_in_model_type_with_fp32_pixels(dtype):
    model = _Vae(dtype)
    out = DecodeGraph(model)(torch.ones((1, 16, 2, 2)))
    assert model.seen == dtype
    assert out.dtype == torch.float32 and out.shape == (1, 2, 2, 3)
