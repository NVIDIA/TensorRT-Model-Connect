# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fp16 components run in fp16 behind fp32 engine inputs and outputs."""

from types import SimpleNamespace

import pytest
import torch

from families.dreamlite.graph import DecodeGraph, DenoisingGraph, TextGraph


class _Text(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.mask = None

    def forward(self, input_ids, attention_mask, position_ids, use_cache, return_dict):
        self.mask = attention_mask
        state = torch.ones((1, input_ids.shape[1], 4), dtype=self.dtype)
        return SimpleNamespace(last_hidden_state=state)


class _Unet(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.seen = []

    def forward(self, sample, timestep, encoder_hidden_states, added_cond_kwargs, **kwargs):
        self.seen = [sample.dtype, encoder_hidden_states.dtype, added_cond_kwargs["time_ids"].dtype]
        return (sample * 2,)


class _Vae(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.seen = None

    def decode(self, latents, return_dict):
        self.seen = latents.dtype
        return (latents[:, :3],)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_text_backbone_runs_in_model_type_with_fp32_conditioning(dtype):
    model = _Text(dtype)
    out = TextGraph(model)(torch.ones((1, 40), dtype=torch.int32))
    assert model.mask.dtype == dtype
    assert model.mask[0, 0, 0, 1] == torch.finfo(dtype).min and model.mask[0, 0, 1, 0] == 0
    assert out.dtype == torch.float32 and out.shape == (1, 6, 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_denoiser_runs_in_model_type_with_fp32_prediction(dtype):
    model = _Unet(dtype)
    out = DenoisingGraph(model)(
        torch.zeros((1, 4, 64, 64)), torch.zeros((1, 3, 2048)), torch.ones((1,))
    )
    assert model.seen == [dtype] * 3
    assert out.dtype == torch.float32 and out.shape == (1, 4, 64, 64)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_decoder_runs_in_model_type_with_fp32_pixels(dtype):
    model = _Vae(dtype)
    out = DecodeGraph(model)(torch.ones((1, 4, 2, 2)))
    assert model.seen == dtype
    assert out.dtype == torch.float32 and out.shape == (1, 2, 2, 3)
