# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest


CONFIG = {
    "model_type": "granitemoeshared",
    "architectures": ["GraniteMoeSharedForCausalLM"],
    "hidden_size": 8,
    "intermediate_size": 4,
    "shared_intermediate_size": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "num_local_experts": 3,
    "num_experts_per_tok": 2,
    "vocab_size": 32,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "attention_multiplier": 0.015625,
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "logits_scaling": 6.0,
    "tie_word_embeddings": True,
    "eos_token_id": 0,
}


def _write_config(tmp_path, **overrides):
    from families.granitemoeshared.config import load_config

    (tmp_path / "config.json").write_text(json.dumps(CONFIG | overrides), encoding="utf-8")
    return load_config(tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"shared_intermediate_size": 0},
        {"shared_intermediate_size": 6.0},
        {"shared_intermediate_size": None},
        {"num_experts_per_tok": 4},
        {"num_attention_heads": 3},
        {"num_key_value_heads": 3},
        {"hidden_size": 4},
        {"logits_scaling": 1e-80},
        {"rms_norm_eps": float("nan")},
        {"rope_theta": float("inf")},
        {"rope_scaling": {"type": "linear", "factor": 2}},
        {"attention_bias": True},
        {"eos_token_id": 32},
    ],
)
def test_config_rejects_invalid_graph_contract(tmp_path, override):
    with pytest.raises(ValueError):
        _write_config(tmp_path, **override)


def test_shared_and_routed_weights_are_loaded_independently(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from families.granitemoeshared.checkpoint import GraniteMoeSharedWeights, expected_tensors

    cfg = _write_config(tmp_path)
    shapes = expected_tensors(cfg)
    assert shapes["model.layers.0.shared_mlp.input_linear.weight"] == (12, 8)
    assert shapes["model.layers.0.shared_mlp.output_linear.weight"] == (8, 6)
    assert shapes["model.layers.0.block_sparse_moe.input_linear.weight"] == (3, 8, 8)
    tensors = {
        name: np.full(shape, index, dtype=np.float32)
        for index, (name, shape) in enumerate(shapes.items())
    }
    save_file(tensors, tmp_path / "model.safetensors")
    loaded = GraniteMoeSharedWeights(tmp_path, cfg).tensors
    assert loaded["embed"] is loaded["lm_head"]
    for key, name in (
        ("shared_in", "shared_mlp.input_linear"),
        ("shared_out", "shared_mlp.output_linear"),
        ("expert_in", "block_sparse_moe.input_linear"),
    ):
        np.testing.assert_array_equal(
            loaded[f"layer.0.{key}"], tensors[f"model.layers.0.{name}.weight"]
        )


@pytest.mark.parametrize("source", ["fp32", "bf16"])
def test_bf16_storage_rounds_fp32_and_keeps_bf16_checkpoints(tmp_path, source):
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file

    from families.granitemoeshared.checkpoint import (
        BF16,
        STORAGE,
        GraniteMoeSharedWeights,
        expected_tensors,
    )

    cfg = _write_config(tmp_path)
    dtype = {"fp32": np.float32, "bf16": ml_dtypes.bfloat16}[source]
    value = np.float32(1 + 2.0**-12)
    tensors = {
        name: np.full(shape, value, np.float32).astype(dtype)
        for name, shape in expected_tensors(cfg).items()
    }
    save_file(tensors, tmp_path / "model.safetensors")
    loaded = GraniteMoeSharedWeights(tmp_path, cfg, STORAGE["bf16"]).tensors
    assert loaded["embed"] is loaded["lm_head"]
    assert {tensor.dtype for tensor in loaded.values()} == {BF16}
    np.testing.assert_array_equal(loaded["layer.1.expert_out"].astype(np.float32), 1.0)
    with pytest.raises(ValueError, match="unsupported"):
        GraniteMoeSharedWeights(tmp_path, cfg, np.float16)


@pytest.mark.parametrize("invalid", ["dtype", "shape", "nonfinite"])
def test_rejects_invalid_shared_weights(tmp_path, invalid):
    import numpy as np
    from safetensors.numpy import save_file

    from families.granitemoeshared.checkpoint import GraniteMoeSharedWeights, expected_tensors

    cfg = _write_config(tmp_path)
    tensors = {name: np.zeros(shape, np.float32) for name, shape in expected_tensors(cfg).items()}
    name = "model.layers.0.shared_mlp.output_linear.weight"
    tensors[name] = {
        "dtype": np.zeros((8, 6), np.int32),
        "shape": np.zeros((6, 8), np.float32),
        "nonfinite": np.full((8, 6), float("inf"), np.float32),
    }[invalid]
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=name):
        GraniteMoeSharedWeights(tmp_path, cfg)


def test_shard_index_cannot_reference_arbitrary_paths(tmp_path):
    from families.granitemoeshared.checkpoint import GraniteMoeSharedWeights

    cfg = _write_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.norm.weight": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid shard filename"):
        GraniteMoeSharedWeights(tmp_path, cfg)


def test_config_uses_reference_defaults_for_omitted_fields(tmp_path):
    import numpy as np

    from families.granitemoeshared.config import load_config

    values = dict(CONFIG)
    expected = {
        "num_key_value_heads": CONFIG["num_attention_heads"],
        "rms_norm_eps": float(np.float32(1e-6)),
        "rope_theta": 10000.0,
        "embedding_multiplier": 1.0,
        "attention_multiplier": 1.0,
        "residual_multiplier": 1.0,
        "logits_scaling": 1.0,
        "tie_word_embeddings": False,
        "eos_token_id": 2,
    }
    for key in expected:
        del values[key]
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")
    cfg = load_config(tmp_path)
    assert {key: getattr(cfg, key) for key in expected} == expected


@pytest.mark.parametrize("field", ["num_key_value_heads", "rms_norm_eps", "tie_word_embeddings"])
def test_config_does_not_treat_explicit_null_as_omitted(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        _write_config(tmp_path, **{field: None})


def test_config_uses_reference_dimension_defaults(tmp_path):
    from families.granitemoeshared.config import load_config

    expected = {
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_hidden_layers": 32,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
    }
    values = {key: value for key, value in CONFIG.items() if key not in expected}
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")
    cfg = load_config(tmp_path)
    assert {key: getattr(cfg, key) for key in expected} == expected


def test_config_requires_a_shared_branch(tmp_path):
    from families.granitemoeshared.config import load_config

    values = {key: value for key, value in CONFIG.items() if key != "shared_intermediate_size"}
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match="shared_intermediate_size"):
        load_config(tmp_path)
