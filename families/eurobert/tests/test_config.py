# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail closed when a configuration requires a different graph."""

import json

import pytest

from families.eurobert.config import ModelConfig


@pytest.fixture
def config():
    return {
        "model_type": "eurobert",
        "architectures": ["EuroBertForTokenClassification"],
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "max_position_embeddings": 512,
        "vocab_size": 128256,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 250000,
        "id2label": {"2": "I-CHEM", "0": "O", "1": "B-CHEM"},
    }


def _parse(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return ModelConfig.from_dir(tmp_path)


def test_label_order(tmp_path, config):
    assert _parse(tmp_path, config).labels == ("O", "B-CHEM", "I-CHEM")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("architectures", ["EuroBertModel"]),
        ("model_type", "llama"),
        ("hidden_size", True),
        ("head_dim", 31),
        ("attention_bias", True),
        ("num_key_value_heads", 1),
        ("rope_scaling", {"rope_type": "dynamic"}),
        ("rope_parameters", {"rope_type": "default", "rope_theta": 10000.0}),
        ("rms_norm_eps", float("nan")),
        ("rms_norm_eps", 1e-50),
        ("rms_norm_eps", 1e-39),
        ("rope_theta", 1e39),
        ("id2label", {"1": "O"}),
    ],
)
def test_unsupported_config(tmp_path, config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        _parse(tmp_path, config)


def test_reject_duplicate_config_key(tmp_path, config):
    serialized = json.dumps(config).replace(
        '"hidden_size": 64', '"hidden_size": 32, "hidden_size": 64'
    )
    (tmp_path / "config.json").write_text(serialized, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate EuroBERT config key: hidden_size"):
        ModelConfig.from_dir(tmp_path)


def test_reject_unexpected_head_weight(tmp_path, config):
    import numpy as np
    from safetensors.numpy import save_file

    from families.eurobert.weights import load_weights

    config.update(
        hidden_size=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=8,
        vocab_size=10,
    )
    parsed = _parse(tmp_path, config)
    weights = {
        "model.embed_tokens.weight": np.zeros((10, 4), dtype=np.float32),
        "model.norm.weight": np.ones(4, dtype=np.float32),
        "classifier.weight": np.ones((3, 4), dtype=np.float32),
        "classifier.bias": np.zeros(3, dtype=np.float32),
    }
    for kind in ("input_layernorm", "post_attention_layernorm"):
        weights[f"model.layers.0.{kind}.weight"] = np.ones(4, dtype=np.float32)
    for projection in ("q", "k", "v", "o"):
        weights[f"model.layers.0.self_attn.{projection}_proj.weight"] = np.ones(
            (4, 4), dtype=np.float32
        )
    for projection in ("gate", "up", "down"):
        shape = (4, 8) if projection == "down" else (8, 4)
        weights[f"model.layers.0.mlp.{projection}_proj.weight"] = np.ones(shape, dtype=np.float32)
    weights["classifier.dense.weight"] = np.ones((4, 4), dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"unexpected=.*classifier\.dense\.weight"):
        load_weights(tmp_path, parsed)
