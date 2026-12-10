# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from families.granitemoe.checkpoint import GraniteMoeWeights, expected_tensors
from families.granitemoe.config import load_config

from safetensors.numpy import save_file


CONFIG = {
    "model_type": "granitemoe",
    "architectures": ["GraniteMoeForCausalLM"],
    "hidden_size": 8,
    "intermediate_size": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "num_local_experts": 3,
    "num_experts_per_tok": 2,
    "vocab_size": 32,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000.0,
    "attention_multiplier": 0.015625,
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "logits_scaling": 6.0,
    "tie_word_embeddings": True,
    "eos_token_id": 0,
}


def _write_config(tmp_path, **overrides):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG | overrides), encoding="utf-8")
    return load_config(tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"num_experts_per_tok": 4},
        {"num_attention_heads": 3},
        {"num_key_value_heads": 3},
        {"hidden_size": 4},
        {"hidden_size": 8.0},
        {"logits_scaling": 1e-80},
        {"rms_norm_eps": 1e-80},
        {"rope_theta": float("inf")},
        {"rope_scaling": {"type": "linear", "factor": 2}},
        {"attention_bias": True},
        {"eos_token_id": 32},
    ],
)
def test_config_rejects_invalid_graph_contract(tmp_path, override):
    with pytest.raises(ValueError):
        _write_config(tmp_path, **override)


def test_packed_expert_layout_and_tied_head(tmp_path):
    cfg = _write_config(tmp_path)
    tensors = {
        name: np.full(shape, index, dtype=np.float32)
        for index, (name, shape) in enumerate(expected_tensors(cfg).items())
    }
    expert = "model.layers.0.block_sparse_moe.input_linear.weight"
    tensors[expert] = np.arange(192, dtype=np.float32).reshape(3, 8, 8)
    save_file(tensors, tmp_path / "model.safetensors")
    reader = GraniteMoeWeights(tmp_path, cfg, np.dtype(np.float32))
    loaded = reader.tensors
    assert loaded["embed"] is loaded["lm_head"]
    np.testing.assert_array_equal(loaded["layer.0.expert_in"], tensors[expert])


def test_rejects_non_float_tensor_before_reading_weights(tmp_path):
    cfg = _write_config(tmp_path)
    tensors = {name: np.zeros(shape, np.float32) for name, shape in expected_tensors(cfg).items()}
    tensors["model.norm.weight"] = np.zeros(8, np.int32)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"model\.norm\.weight.*dtype"):
        GraniteMoeWeights(tmp_path, cfg, np.dtype(np.float32))


def test_shard_index_cannot_reference_arbitrary_paths(tmp_path):
    cfg = _write_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.norm.weight": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid shard filename"):
        GraniteMoeWeights(tmp_path, cfg, np.dtype(np.float32))
