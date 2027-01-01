# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.youtu.model import build, geometry, load_weights, rotary_tables


def test_independent_key_value_widths_and_rotary():
    import torch
    from transformers import YoutuConfig
    from transformers.models.youtu.modeling_youtu import YoutuRotaryEmbedding

    config = YoutuConfig(hidden_size=2048, num_attention_heads=16, num_key_value_heads=16,
        qk_nope_head_dim=128, qk_rope_head_dim=64, qk_head_dim=192, v_head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 1600000.0})
    assert geometry(config.to_dict()) == (3072, 2048)
    with pytest.raises(ValueError, match="non-rotary"):
        geometry({**config.to_dict(), "qk_head_dim": 128})
    rotary = YoutuRotaryEmbedding(config)
    cos, sin = rotary(torch.zeros(1, 128, 64), torch.arange(128).reshape(1, -1))
    actual = rotary_tables(128, 64, 1600000.0)
    np.testing.assert_allclose(actual[0], cos.numpy()[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], sin.numpy()[0], atol=2e-6, rtol=2e-6)


def test_checkpoint_tied_head_and_required_latent_norm(tmp_path):
    import torch
    from safetensors.torch import save_file
    from transformers import YoutuConfig, YoutuForCausalLM

    config = YoutuConfig(hidden_size=16, intermediate_size=24, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=1, vocab_size=32, q_lora_rank=12, kv_lora_rank=8,
        qk_nope_head_dim=8, qk_rope_head_dim=8, qk_head_dim=16, v_head_dim=8,
        initializer_range=0.02, embedding_initializer_range=0.04, tie_word_embeddings=True)
    state = {name: tensor.to(torch.bfloat16).clone()
             for name, tensor in YoutuForCausalLM(config).state_dict().items()}
    del state["lm_head.weight"]
    save_file(state, tmp_path / "model.safetensors")
    weights = load_weights(tmp_path, config.to_dict())
    np.testing.assert_array_equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"])
    np.testing.assert_array_equal(weights["model.embed_tokens.weight"], state["model.embed_tokens.weight"].float().numpy())
    del state["model.layers.0.self_attn.kv_a_layernorm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="kv_a_layernorm.weight"):
        load_weights(tmp_path, config.to_dict())


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_cached_decoder_matches_upstream(precision):
    from families.youtu.tests.decoder_check import check_cached_decoder

    check_cached_decoder(precision)


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "youtu", "text_generation", "fp16")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
