# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.olmoe.model import build, geometry, load_weights, rotary_tables


def test_sparse_expert_geometry_and_rotary():
    import torch
    from transformers import OlmoeConfig
    from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding

    config = OlmoeConfig(hidden_size=2048, num_attention_heads=16, num_key_value_heads=16,
        num_hidden_layers=16, intermediate_size=1024, num_experts=64, num_experts_per_tok=8)
    assert geometry(config.to_dict()) == 128
    with pytest.raises(ValueError, match="active experts"):
        geometry({**config.to_dict(), "num_experts_per_tok": 65})
    rotary = OlmoeRotaryEmbedding(config)
    cos, sin = rotary(torch.zeros(1, 128, 128), torch.arange(128).reshape(1, -1))
    actual = rotary_tables(128, 128, 10000.0)
    np.testing.assert_allclose(actual[0], cos.numpy()[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], sin.numpy()[0], atol=2e-6, rtol=2e-6)


def test_checkpoint_expert_packing_and_required_qk_norm(tmp_path):
    import torch
    from safetensors.torch import save_file
    from transformers import OlmoeConfig, OlmoeForCausalLM

    config = OlmoeConfig(hidden_size=16, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=1, intermediate_size=24, num_experts=4, num_experts_per_tok=2, vocab_size=32)
    state = OlmoeForCausalLM(config).state_dict()
    gate_up = state.pop("model.layers.0.mlp.experts.gate_up_proj")
    down = state.pop("model.layers.0.mlp.experts.down_proj")
    for expert in range(4):
        prefix = f"model.layers.0.mlp.experts.{expert}."
        state[prefix + "gate_proj.weight"] = gate_up[expert, :24].contiguous()
        state[prefix + "up_proj.weight"] = gate_up[expert, 24:].contiguous()
        state[prefix + "down_proj.weight"] = down[expert].contiguous()
    save_file(state, tmp_path / "model.safetensors")
    weights = load_weights(tmp_path, config.to_dict())
    np.testing.assert_array_equal(weights["model.layers.0.mlp.gate_up"], gate_up.numpy().transpose(0, 2, 1))
    np.testing.assert_array_equal(weights["model.layers.0.mlp.down"], down.numpy().transpose(0, 2, 1))
    sixteen = load_weights(tmp_path, config.to_dict(), "bf16")

    def bits(value):
        return value.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)

    np.testing.assert_array_equal(sixteen["model.layers.0.mlp.gate_up"], bits(gate_up).transpose(0, 2, 1))
    np.testing.assert_array_equal(sixteen["model.layers.0.self_attn.q_proj.weight"],
                                  bits(state["model.layers.0.self_attn.q_proj.weight"]))
    assert sixteen["lm_head.weight"].dtype == np.uint16
    assert sixteen["model.layers.0.mlp.gate.weight"].dtype == np.float32
    assert sixteen["model.norm.weight"].dtype == np.float32
    with pytest.raises(ValueError, match="precision"):
        load_weights(tmp_path, config.to_dict(), "fp16")
    del state["model.layers.0.self_attn.q_norm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="q_norm"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "olmoe", "text_generation", "fp32")
    for update in ({"precision": "fp16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tiny_engine_matches_transformers(precision):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.olmoe.tests.decoder_check import check_cached_decoder
    check_cached_decoder(precision)
