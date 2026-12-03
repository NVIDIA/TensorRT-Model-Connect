# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.glm4.config import load_config
from families.glm4.rope import rope_tables
from families.glm4.weights import load_weights


def write_config(path, **overrides):
    config = {
        "model_type": "glm4",
        "architectures": ["Glm4ForCausalLM"],
        "vocab_size": 300,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "eos_token_id": [1, 2, 3],
    }
    config.update(overrides)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "glm"},
        {"num_attention_heads": 3},
        {"num_key_value_heads": 0},
        {"partial_rotary_factor": 0.375},
        {"rope_scaling": {"rope_type": "linear", "factor": 2}},
        {"eos_token_id": [300]},
        {"eos_token_id": [True]},
        {"eos_token_id": [1, 1]},
        {"attention_bias": True},
        {"rms_norm_eps": float("nan")},
        {"rms_norm_eps": 1e-50},
        {"rope_theta": 1e-50},
    ],
)
def test_rejects_unsupported_or_invalid_configs(tmp_path, overrides):
    write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_reads_partial_rotary_config_and_all_stop_tokens(tmp_path):
    write_config(tmp_path)
    config = load_config(tmp_path)
    assert config.rotary_dim == 4
    assert config.eos_token_ids == (1, 2, 3)
    cos, sin = rope_tables(config, 32)
    angle = np.array([1, 0.01], dtype=np.float32)
    assert cos.dtype == sin.dtype == np.float32
    np.testing.assert_allclose(cos[1], np.cos(angle))
    np.testing.assert_allclose(sin[1], np.sin(angle))


def tiny_tensors():
    weights = {
        "model.embed_tokens.weight": np.ones((300, 16), dtype=np.float32),
        "model.norm.weight": np.ones(16, dtype=np.float32),
        "lm_head.weight": np.ones((300, 16), dtype=np.float32),
    }
    layer = {
        "input_layernorm": (16,),
        "post_self_attn_layernorm": (16,),
        "post_attention_layernorm": (16,),
        "post_mlp_layernorm": (16,),
        "self_attn.q_proj": (16, 16),
        "self_attn.k_proj": (8, 16),
        "self_attn.v_proj": (8, 16),
        "self_attn.o_proj": (16, 16),
        "mlp.gate_up_proj": (48, 16),
        "mlp.down_proj": (16, 24),
    }
    for value, (name, shape) in enumerate(layer.items(), start=1):
        weights[f"model.layers.0.{name}.weight"] = np.full(shape, value, dtype=np.float32)
    return weights


def test_maps_exact_projection_and_four_norms(tmp_path):
    write_config(tmp_path)
    save_file(tiny_tensors(), tmp_path / "model.safetensors")
    loaded = load_weights(tmp_path, load_config(tmp_path))
    assert loaded.embedding.dtype == ml_dtypes.bfloat16
    decoded = loaded.layers[0]
    for value, norm in enumerate(
        (
            decoded.input_norm,
            decoded.attn_output_norm,
            decoded.mlp_input_norm,
            decoded.mlp_output_norm,
        ),
        start=1,
    ):
        assert np.all(norm == value)
    assert decoded.gate_up_proj.shape == (48, 16)
    assert np.all(decoded.gate_up_proj == 9)


def test_rejects_checkpoint_index_that_escapes_model_directory(tmp_path):
    write_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "../external.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shard"):
        load_weights(tmp_path, load_config(tmp_path))


def test_maps_the_transformers_bf16_shards_without_widening(tmp_path):
    import torch
    from transformers import Glm4Config, Glm4ForCausalLM

    reference = Glm4ForCausalLM(
        Glm4Config(
            vocab_size=300,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
            attention_bias=False,
            tie_word_embeddings=False,
            eos_token_id=[1, 2, 3],
            pad_token_id=0,
        )
    ).to(torch.bfloat16)
    reference.save_pretrained(tmp_path, max_shard_size=1000)
    config = load_config(tmp_path)
    result = load_weights(tmp_path, config)
    layer = reference.model.layers[0]
    for mapped, original in (
        (result.embedding, reference.model.embed_tokens.weight),
        (result.layers[0].gate_up_proj, layer.mlp.gate_up_proj.weight),
        (result.layers[0].attn_output_norm, layer.post_self_attn_layernorm.weight),
        (result.final_norm, reference.model.norm.weight),
    ):
        assert mapped.dtype == ml_dtypes.bfloat16
        np.testing.assert_array_equal(
            mapped.view(np.int16), original.detach().view(torch.int16).numpy()
        )


@pytest.mark.parametrize(
    ("name", "weight"),
    [
        ("model.layers.0.input_layernorm.weight", np.ones(17, dtype=np.float32)),
        ("model.layers.0.input_layernorm.weight", np.ones(16, dtype=np.int32)),
        ("lm_head.weight", np.zeros((299, 16), dtype=np.float32)),
        ("unused.weight", np.zeros(1, dtype=np.float32)),
    ],
)
def test_invalid_tensor_header_is_rejected_before_payload_read(tmp_path, monkeypatch, name, weight):
    from families.glm4 import weights

    write_config(tmp_path)
    tensors = tiny_tensors()
    tensors[name] = weight
    save_file(tensors, tmp_path / "model.safetensors")
    opened = weights.safe_open

    class HeaderOnlyReader:
        def __init__(self, path, framework):
            self.reader = opened(path, framework=framework)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, key):
            return self.reader.get_slice(key)

        def get_tensor(self, key):
            raise AssertionError(f"attempted to read invalid tensor payload: {key}")

    monkeypatch.setattr(weights, "safe_open", HeaderOnlyReader)
    with pytest.raises(ValueError, match=name):
        load_weights(tmp_path, load_config(tmp_path))


def test_config_rejects_duplicate_json_fields(tmp_path):
    write_config(tmp_path)
    path = tmp_path / "config.json"
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw[:-1] + ', "head_dim": 8}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'head_dim'"):
        load_config(tmp_path)


def test_shard_index_rejects_duplicate_nested_keys(tmp_path):
    write_config(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        '{"weight_map":{"x":"model-00001-of-00001.safetensors",'
        '"x":"model-00001-of-00001.safetensors"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate key 'x'"):
        load_weights(tmp_path, load_config(tmp_path))


@pytest.mark.parametrize("epsilon", [None, 1e-5])
def test_rms_norm_epsilon_matches_transformers(tmp_path, epsilon):
    from transformers import Glm4Config

    write_config(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if epsilon is None:
        del config["rms_norm_eps"]
    else:
        config["rms_norm_eps"] = epsilon
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert load_config(tmp_path).rms_norm_eps == Glm4Config.from_dict(config).rms_norm_eps


def test_omitted_attention_bias_uses_unsupported_transformers_default(tmp_path):
    from transformers import Glm4Config

    write_config(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["attention_bias"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert Glm4Config.from_dict(config).attention_bias is True
    with pytest.raises(ValueError, match="bias-free attention"):
        load_config(tmp_path)


def test_rope_rejects_fp32_angles_outside_range(tmp_path):
    write_config(
        tmp_path, hidden_size=1024, head_dim=512, rope_theta=2e-38, max_position_embeddings=4096
    )
    with pytest.raises(ValueError, match="RoPE angles"):
        rope_tables(load_config(tmp_path), 4096)
