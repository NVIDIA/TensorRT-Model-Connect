# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.exaone4.model import engine_groups, load_weights, required_shapes, validate_config


def _config():
    return {
        "model_type": "exaone4",
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 83,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "max_position_embeddings": 32,
        "sliding_window": 3,
        "layer_types": ["sliding_attention"] * 3
        + ["full_attention"]
        + ["sliding_attention"] * 3
        + ["full_attention"],
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
    }


def test_engine_partition_preserves_the_complete_checkpoint():
    config = _config()
    groups = list(engine_groups(config))
    assigned = [name for group in groups for name in group[-1]]
    assert len(assigned) == len(set(assigned))
    shapes = required_shapes(config)
    assert set(assigned) == set(shapes)
    embedding, first_block, second_block, head = groups
    assert embedding == ("embedding.plan", "embedding", 0, 0, {"model.embed_tokens.weight"})
    assert head == ("head.plan", "head", 0, 0, {"model.norm.weight", "lm_head.weight"})
    for group, first, last in ((first_block, 0, 4), (second_block, 4, 8)):
        assert group[:4] == (f"block_{first}.plan", "block", first, last)
        assert group[-1] == {
            name
            for name in shapes
            if name.startswith("model.layers.") and first <= int(name.split(".")[2]) < last
        }


@pytest.mark.parametrize("fields", [
    {}, {"bos_token_id": None}, {"bos_token_id": -1}, {"bos_token_id": 83}, {"bos_token_id": True},
])
def test_config_rejects_invalid_bos_token_id(fields):
    config = _config()
    del config["bos_token_id"]
    config.update(fields)
    with pytest.raises(ValueError, match="bos_token_id"):
        validate_config(config)


def test_hybrid_geometry_rejects_missing_types_and_wrong_head_norms():
    config = _config()
    config["layer_types"] = config["layer_types"][:-1]
    with pytest.raises(ValueError, match="local/global"):
        validate_config(config)
    shapes = required_shapes(_config())
    assert shapes["model.layers.0.self_attn.q_norm.weight"] == (8,)
    assert shapes["model.layers.0.post_feedforward_layernorm.weight"] == (32,)


def test_index_rejects_missing_tensors_and_unsafe_shard_paths(tmp_path):
    config = _config()
    names = {"model.embed_tokens.weight"}
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="omits"):
        load_weights(tmp_path, config, names)
    index.write_text(json.dumps({"weight_map": {name: "../weights.safetensors" for name in names}}))
    with pytest.raises(ValueError, match="unsafe"):
        load_weights(tmp_path, config, names)
