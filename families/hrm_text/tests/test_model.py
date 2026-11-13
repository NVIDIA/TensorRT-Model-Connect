# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.hrm_text.model import build, geometry, load_weights


def test_recurrent_cache_slot_count_is_not_the_stack_depth():
    from transformers import HrmTextConfig

    config = HrmTextConfig(hidden_size=16, num_attention_heads=2, head_dim=8, num_hidden_layers=1,
                          H_cycles=2, L_cycles=2).to_dict()
    assert config["num_hidden_layers"] == 6
    assert geometry(config) == 1
    with pytest.raises(NotImplementedError, match="bidirectional"):
        geometry({**config, "prefix_lm": False})


def test_published_fused_weight_conversion(tmp_path):
    from safetensors.torch import save_file
    import torch
    from transformers import HrmTextConfig, HrmTextForCausalLM

    config = HrmTextConfig(hidden_size=16, intermediate_size=24, num_attention_heads=2, head_dim=8,
        num_hidden_layers=1, H_cycles=2, L_cycles=2, vocab_size=32, max_position_embeddings=16)
    original = HrmTextForCausalLM(config).state_dict()
    fused = dict(original)
    for stack in ("L_module", "H_module"):
        prefix = f"model.{stack}.layers.0"
        fused[prefix + ".attn.gqkv_proj.weight"] = torch.cat([
            fused.pop(prefix + ".self_attn." + component + ".weight")
            for component in ("gate_proj", "q_proj", "k_proj", "v_proj")])
        fused[prefix + ".attn.o_proj.weight"] = fused.pop(prefix + ".self_attn.o_proj.weight")
        fused[prefix + ".mlp.gate_up_proj.weight"] = torch.cat([
            fused.pop(prefix + ".mlp." + component + ".weight") for component in ("gate_proj", "up_proj")])
    save_file(fused, tmp_path / "model.safetensors")
    actual = load_weights(tmp_path, config.to_dict())
    assert actual.keys() == original.keys()
    for name, tensor in original.items():
        np.testing.assert_array_equal(actual[name], tensor.numpy())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "hrm_text", "text_generation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
