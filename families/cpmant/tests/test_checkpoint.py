# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.cpmant.checkpoint import Config, expected_shapes, load_weights


CONFIG = {
    "model_type": "cpmant",
    "architectures": ["CPMAntForCausalLM"],
    "torch_dtype": "float32",
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "dim_head": 4,
    "dim_ff": 12,
    "vocab_size": 16,
    "segment_types": 4,
    "prompt_length": 3,
    "prompt_types": 4,
    "position_bias_num_buckets": 8,
    "position_bias_max_distance": 16,
    "mask_modules": None,
    "pad_token_id": 0,
    "bos_token_id": 6,
    "eos_token_id": 7,
    "eps": 1e-6,
}


@pytest.mark.parametrize(
    "field,value",
    [
        ("torch_dtype", "float16"),
        ("position_bias_num_buckets", 5),
        ("eps", float("inf")),
        ("segment_types", 2),
        ("prompt_types", 2),
        ("pad_token_id", 1),
        ("mask_modules", [[True, False]]),
    ],
)
def test_rejects_unsupported_config(field, value):
    with pytest.raises(ValueError, match=field):
        Config.from_dict({**CONFIG, field: value})


def test_legacy_index_names_and_shapes():
    expected = expected_shapes(Config.from_dict(CONFIG))
    assert len(expected) == 14
    assert expected["lm_head.weight"] == (16, 8)
    assert expected["input_embedding.weight"] == (28, 8)
    assert expected["position_bias.relative_attention_bias"] == (24, 2)
    assert expected["encoder.layers.0.ffn.ffn.w_out.weight"] == (8, 12)


@pytest.mark.parametrize(
    "defect",
    ["none", "path", "nonfinite", "narrowed", "shape", "extra", "missing_head", "bad_head"],
)
def test_restricted_sharded_loader(tmp_path, defect):
    torch = pytest.importorskip("torch")
    config = Config.from_dict(CONFIG)
    state = {name: torch.zeros(shape) for name, shape in expected_shapes(config).items()}
    stem = "pytorch_model"
    shard = f"{stem}-00001-of-00001.bin"
    state["lm_head.weight"] = torch.ones((config.vocab_size, config.hidden_size))
    weight_map = dict.fromkeys(state.keys() - {"lm_head.weight"}, shard)
    if defect == "missing_head":
        del state["lm_head.weight"]
    if defect == "bad_head":
        state["lm_head.weight"] = state["lm_head.weight"][:, :-1]
    key = "encoder.output_layernorm.weight"
    if defect == "path":
        weight_map[key] = "../" + shard
    if defect == "nonfinite":
        state[key][0] = float("inf")
    if defect == "narrowed":
        state[key] = state[key].half()
    if defect == "shape":
        state[key] = state[key][:1]
    if defect == "extra":
        state["unexpected.weight"] = torch.zeros(1)
    torch.save(state, tmp_path / shard)
    (tmp_path / f"{stem}.bin.index.json").write_text(json.dumps({"weight_map": weight_map}))
    if defect == "none":
        weights = load_weights(tmp_path, config)
        assert weights.keys() == state.keys()
        assert weights[key].dtype.name == "float32"
        assert (weights["lm_head.weight"] == 1).all()
    else:
        with pytest.raises(ValueError):
            load_weights(tmp_path, config)


@pytest.mark.parametrize(
    "name,limit",
    [
        ("num_hidden_layers", 128),
        ("num_attention_heads", 128),
        ("dim_head", 256),
        ("vocab_size", 1_000_000),
    ],
)
def test_native_dimension_limits(name, limit):
    assert getattr(Config.from_dict({**CONFIG, name: limit}), name) == limit
    with pytest.raises(ValueError, match=name):
        Config.from_dict({**CONFIG, name: limit + 1})
