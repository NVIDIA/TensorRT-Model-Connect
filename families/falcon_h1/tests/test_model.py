# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.falcon_h1.model import build, geometry, load_weights, rotary_tables, state_specs


def test_mamba2_heads_and_parallel_attention_geometry():
    from transformers import FalconH1Config

    config = FalconH1Config(hidden_size=512, intermediate_size=768, num_hidden_layers=24,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64, mamba_d_ssm=768,
        mamba_n_heads=24, mamba_d_head=32, mamba_d_state=64, mamba_n_groups=1,
        mamba_rms_norm=False, projectors_bias=False).to_dict()
    assert geometry(config) == (64, 768, 896)
    assert len(state_specs(config, 128)) == 96
    assert {tuple(value["shape"]) for value in state_specs(config, 128)} == {(896, 4), (768, 64), (128, 128)}
    with pytest.raises(ValueError, match="SSM width"):
        geometry({**config, "mamba_n_heads": 23})


def test_rotary_matches_upstream():
    import torch
    from transformers import FalconH1Config
    from transformers.models.falcon_h1.modeling_falcon_h1 import FalconH1RotaryEmbedding

    config = FalconH1Config(hidden_size=512, num_attention_heads=8, head_dim=64,
                           rope_parameters={"rope_type": "default", "rope_theta": 100000000000.0})
    rotary = FalconH1RotaryEmbedding(config)
    cos, sin = rotary(torch.zeros(1, 128, 512), torch.arange(128).reshape(1, -1))
    actual = rotary_tables(128, 64, 100000000000.0)
    np.testing.assert_allclose(actual[0], cos.numpy()[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], sin.numpy()[0], atol=2e-6, rtol=2e-6)


def test_checkpoint_requires_headwise_time_bias(tmp_path):
    from safetensors.torch import save_file
    from transformers import FalconH1Config, FalconH1ForCausalLM

    config = FalconH1Config(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32,
        mamba_d_ssm=16, mamba_n_heads=2, mamba_d_head=8, mamba_d_state=4, mamba_n_groups=1,
        mamba_rms_norm=False, projectors_bias=False, tie_word_embeddings=True)
    state = {name: value.clone() for name, value in FalconH1ForCausalLM(config).state_dict().items()}
    del state["lm_head.weight"]
    save_file(state, tmp_path / "model.safetensors")
    weights = load_weights(tmp_path, config.to_dict())
    np.testing.assert_array_equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"])
    del state["model.layers.0.mamba.dt_bias"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="dt_bias"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "falcon_h1", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
