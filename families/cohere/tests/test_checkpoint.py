# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.cohere.config import load_config
from families.cohere.rope import rope_tables
from families.cohere.weights import load_weights

TINY = {
    "model_type": "cohere",
    "architectures": ["CohereForCausalLM"],
    "vocab_size": 300,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "max_position_embeddings": 32,
    "layer_norm_eps": 1e-5,
    "logit_scale": 0.0625,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "attention_bias": False,
    "use_qk_norm": False,
    "tie_word_embeddings": True,
    "bos_token_id": 5,
    "eos_token_id": 7,
}


def write_config(path, **overrides):
    config = dict(TINY)
    config.update(overrides)
    config = {key: value for key, value in config.items() if value is not ...}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "cohere2"},
        {"architectures": ["Cohere2ForCausalLM"]},
        {"num_attention_heads": 3},
        {"num_key_value_heads": 0},
        {"num_key_value_heads": 3},
        {"use_qk_norm": True},
        {"tie_word_embeddings": False},
        {"attention_bias": True},
        {"hidden_act": "gelu"},
        {"rope_scaling": {"rope_type": "linear", "factor": 2}},
        {"sliding_window": 4},
        {"eos_token_id": 300},
        {"eos_token_id": [True]},
        {"eos_token_id": [1, 1]},
        {"bos_token_id": 300},
        {"layer_norm_eps": float("nan")},
        {"layer_norm_eps": 1e-50},
        {"logit_scale": 0.0},
        {"rope_theta": 1e-50},
    ],
)
def test_rejects_unsupported_or_invalid_configs(tmp_path, overrides):
    write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_reads_geometry_and_transformers_defaults(tmp_path):
    from transformers import CohereConfig

    write_config(
        tmp_path,
        num_key_value_heads=...,
        layer_norm_eps=...,
        logit_scale=...,
        use_qk_norm=...,
        tie_word_embeddings=...,
        attention_bias=...,
    )
    config = load_config(tmp_path)
    reference = CohereConfig.from_dict(json.loads((tmp_path / "config.json").read_text()))
    assert config.head_dim == 8
    assert config.num_key_value_heads == reference.num_key_value_heads == 2
    assert config.layer_norm_eps == reference.layer_norm_eps
    assert config.logit_scale == reference.logit_scale
    assert config.eos_token_ids == (7,)
    cos, sin = rope_tables(config, 32)
    angle = np.array([1, 0.1, 0.01, 0.001], dtype=np.float32)
    assert cos.dtype == sin.dtype == np.float32
    np.testing.assert_allclose(cos[1], np.cos(angle), rtol=1e-6)
    np.testing.assert_allclose(sin[1], np.sin(angle), rtol=1e-6)


def test_rope_theta_defaults_to_the_transformers_value(tmp_path):
    from transformers import CohereConfig

    write_config(tmp_path, rope_theta=...)
    reference = CohereConfig.from_dict(json.loads((tmp_path / "config.json").read_text()))
    assert load_config(tmp_path).rope_theta == reference.rope_parameters["rope_theta"] == 500000.0


def tiny_tensors():
    weights = {
        "model.embed_tokens.weight": np.ones((300, 16), dtype=np.float16),
        "model.norm.weight": np.ones(16, dtype=np.float16),
    }
    layer = {
        "input_layernorm": (16,),
        "self_attn.q_proj": (16, 16),
        "self_attn.k_proj": (8, 16),
        "self_attn.v_proj": (8, 16),
        "self_attn.o_proj": (16, 16),
        "mlp.gate_proj": (24, 16),
        "mlp.up_proj": (24, 16),
        "mlp.down_proj": (16, 24),
    }
    for value, (name, shape) in enumerate(layer.items(), start=1):
        weights[f"model.layers.0.{name}.weight"] = np.full(shape, value, dtype=np.float16)
    return weights


def test_maps_each_projection_and_the_shared_norm(tmp_path):
    write_config(tmp_path)
    save_file(tiny_tensors(), tmp_path / "model.safetensors")
    loaded = load_weights(tmp_path, load_config(tmp_path))
    assert loaded.embedding.dtype == np.float16
    decoded = loaded.layers[0]
    for value, tensor in enumerate(
        (
            decoded.input_norm,
            decoded.q_proj,
            decoded.k_proj,
            decoded.v_proj,
            decoded.o_proj,
            decoded.gate_proj,
            decoded.up_proj,
            decoded.down_proj,
        ),
        start=1,
    ):
        assert tensor.dtype == np.float16
        assert np.all(tensor == value)


def test_rejects_checkpoint_index_that_escapes_model_directory(tmp_path):
    write_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "../external.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shard"):
        load_weights(tmp_path, load_config(tmp_path))


def test_maps_the_transformers_fp16_shards_without_widening(tmp_path):
    import torch
    from transformers import CohereConfig, CohereForCausalLM

    write_config(tmp_path)
    reference = CohereForCausalLM(
        CohereConfig.from_dict(json.loads((tmp_path / "config.json").read_text()))
    ).to(torch.float16)
    reference.save_pretrained(tmp_path, max_shard_size=1000)
    result = load_weights(tmp_path, load_config(tmp_path))
    layer = reference.model.layers[0]
    for mapped, original in (
        (result.embedding, reference.model.embed_tokens.weight),
        (result.layers[0].gate_proj, layer.mlp.gate_proj.weight),
        (result.layers[0].input_norm, layer.input_layernorm.weight),
        (result.final_norm, reference.model.norm.weight),
    ):
        assert mapped.dtype == np.float16
        np.testing.assert_array_equal(
            mapped.view(np.int16), original.detach().view(torch.int16).numpy()
        )


@pytest.mark.parametrize(
    ("name", "weight"),
    [
        ("model.layers.0.input_layernorm.weight", np.ones(17, dtype=np.float16)),
        ("model.layers.0.input_layernorm.weight", np.ones(16, dtype=np.float32)),
        ("lm_head.weight", np.zeros((300, 16), dtype=np.float16)),
        ("unused.weight", np.zeros(1, dtype=np.float16)),
    ],
)
def test_invalid_tensor_header_is_rejected_before_payload_read(tmp_path, monkeypatch, name, weight):
    from families.cohere import weights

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
    path.write_text(raw[:-1] + ', "hidden_size": 16}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'hidden_size'"):
        load_config(tmp_path)


def test_rope_rejects_fp32_angles_outside_range(tmp_path):
    write_config(
        tmp_path,
        hidden_size=1024,
        num_attention_heads=2,
        num_key_value_heads=2,
        rope_theta=2e-38,
        max_position_embeddings=4096,
    )
    with pytest.raises(ValueError, match="RoPE angles"):
        rope_tables(load_config(tmp_path), 4096)
