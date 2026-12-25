# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from tensorrt_model_connect import BuildRequest
from families.sana.model import build, validate_scheduler


@pytest.mark.parametrize(
    "change",
    [
        {"precision": "fp16"},
        {"dynamic_kv_cache": True},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"image_width": 512},
        {"image_height": 512},
        {"max_sequence_length": 128},
    ],
)
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="sana",
        task="text_to_image",
        precision="fp32",
    )
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


@pytest.mark.parametrize(
    "change",
    [
        {"prediction_type": "epsilon"},
        {"solver_order": 3},
        {"solver_type": "heun"},
        {"flow_shift": 1.0},
        {"thresholding": True},
    ],
)
def test_other_solver_dataflows_are_rejected(change):
    config = {
        "algorithm_type": "dpmsolver++",
        "prediction_type": "flow_prediction",
        "solver_order": 2,
        "solver_type": "midpoint",
        "use_flow_sigmas": True,
        "final_sigmas_type": "zero",
        "lower_order_final": True,
        "thresholding": False,
        "num_train_timesteps": 1000,
        "flow_shift": 3.0,
        "use_karras_sigmas": False,
        "use_lu_lambdas": False,
        "use_exponential_sigmas": False,
        "use_beta_sigmas": False,
    }
    with pytest.raises(NotImplementedError):
        validate_scheduler({**config, **change})


def test_bf16_cross_attention_runs_the_scores_in_fp32():
    import torch
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.sana_transformer import SanaAttnProcessor2_0
    from families.sana.graph import FP32CrossAttention

    torch.manual_seed(0)
    attn = Attention(
        query_dim=32,
        cross_attention_dim=24,
        heads=4,
        dim_head=8,
        bias=True,
        processor=SanaAttnProcessor2_0(),
    ).eval()
    hidden, context = torch.randn(1, 16, 32) * 30, torch.randn(1, 6, 24)
    mask = (1 - torch.tensor([[1.0, 1.0, 0, 0, 0, 0]])) * -10000.0
    with torch.inference_mode():
        expected = attn(hidden, encoder_hidden_states=context, attention_mask=mask[:, None])
        attn.set_processor(FP32CrossAttention())
        actual = attn(hidden, encoder_hidden_states=context, attention_mask=mask[:, None])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        attn.to(torch.bfloat16)
        reduced = attn(
            hidden.bfloat16(),
            encoder_hidden_states=context.bfloat16(),
            attention_mask=mask[:, None].bfloat16(),
        )
    assert reduced.dtype == torch.bfloat16
    assert (reduced.float() - expected).norm() / expected.norm() < 0.02
