# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.jamba.model import build, geometry, layout, load_weights, state_specs


def test_hybrid_layout_and_state_geometry():
    from transformers import JambaConfig

    config = JambaConfig().to_dict()
    config.update({"hidden_size": 512, "intermediate_size": 2048, "num_hidden_layers": 16,
                   "num_attention_heads": 8, "num_key_value_heads": 2, "num_experts": 8})
    assert geometry(config) == 64
    assert [i for i, (kind, _) in enumerate(layout(config)) if kind == "attention"] == [4, 12]
    assert [experts for _, experts in layout(config)] == [1, 8] * 8
    specs = state_specs(config, 128)
    assert {tuple(value["shape"]) for value in specs} == {(1024, 4), (1024, 16), (128, 128)}
    assert len(specs) == 32
    with pytest.raises(ValueError, match="KV head"):
        geometry({**config, "num_key_value_heads": 3})


def test_checkpoint_expert_packing_and_required_selective_norm(tmp_path):
    from safetensors.torch import save_file
    from transformers import JambaConfig, JambaForCausalLM

    config = JambaConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, num_experts=4, num_experts_per_tok=2,
        attn_layer_period=3, attn_layer_offset=2, mamba_d_state=4, mamba_dt_rank=4,
        mamba_expand=2, use_mamba_kernels=False, vocab_size=32)
    state = JambaForCausalLM(config).state_dict()
    packed = {}
    for layer, (_, experts) in enumerate(layout(config.to_dict())):
        if experts == 1:
            continue
        prefix = f"model.layers.{layer}.feed_forward"
        gate_up = state.pop(prefix + ".experts.gate_up_proj")
        down = state.pop(prefix + ".experts.down_proj")
        packed[prefix] = (gate_up.numpy().transpose(0, 2, 1), down.numpy().transpose(0, 2, 1))
        for expert in range(experts):
            state[f"{prefix}.experts.{expert}.gate_proj.weight"] = gate_up[expert, :24].contiguous()
            state[f"{prefix}.experts.{expert}.up_proj.weight"] = gate_up[expert, 24:].contiguous()
            state[f"{prefix}.experts.{expert}.down_proj.weight"] = down[expert].contiguous()
    save_file(state, tmp_path / "model.safetensors")
    weights = load_weights(tmp_path, config.to_dict())
    for prefix, (gate_up, down) in packed.items():
        np.testing.assert_array_equal(weights[prefix + ".gate_up"], gate_up)
        np.testing.assert_array_equal(weights[prefix + ".down"], down)
    del state["model.layers.0.mamba.b_layernorm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="b_layernorm.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "jamba", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


def test_single_slot_cannot_hold_a_prefix_and_continuation(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "jamba", "text_continuation", "fp32",
                           max_sequence_length=1)
    with pytest.raises(ValueError, match="at least two sequence slots"):
        build(request, None)
