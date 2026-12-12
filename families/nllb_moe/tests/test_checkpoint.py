# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.nllb_moe.checkpoint import Config, load_json, load_weight_index


def config(**updates):
    fields = {
        "model_type": "nllb-moe",
        "architectures": ["NllbMoeModel"],
        "d_model": 16,
        "vocab_size": 32,
        "pad_token_id": 1,
        "max_position_embeddings": 32,
        "encoder_layers": 4,
        "decoder_layers": 3,
        "encoder_sparse_step": 2,
        "decoder_sparse_step": 3,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 32,
        "decoder_ffn_dim": 48,
        "num_experts": 4,
        "moe_eval_capacity_token_fraction": 1.0,
        "moe_token_dropout": 0.2,
        "second_expert_policy": "all",
        "activation_function": "relu",
        "scale_embedding": True,
        "router_dtype": "float32",
    }
    return fields | updates


def test_encoder_and_decoder_have_independent_shapes_and_sparse_layers():
    settings = Config.from_dict(config(), max_sequence_length=9)
    assert settings.max_sequence_length == 9
    assert settings.encoder.sparse_layers == (1, 3)
    assert settings.decoder.sparse_layers == (2,)
    assert settings.decoder.attention_heads == 2
    assert settings.decoder.ffn_width == 48


@pytest.mark.parametrize(
    "update",
    [
        {"d_model": 18},
        {"vocab_size": True},
        {"pad_token_id": 32},
        {"num_experts": 1},
        {"moe_eval_capacity_token_fraction": 0.5},
        {"normalize_router_prob_before_dropping": True},
        {"batch_prioritized_routing": True},
        {"moe_eval_capacity_token_fraction": True},
        {"normalize_router_prob_before_dropping": None},
        {"batch_prioritized_routing": 0},
        {"router_bias": None},
        {"second_expert_policy": "random"},
        {"dtype": "bfloat16"},
    ],
)
def test_config_rejects_unsupported_or_invalid_models(update):
    with pytest.raises(ValueError):
        Config.from_dict(config(**update), max_sequence_length=9)


def test_profile_cannot_exceed_checkpoint_limit():
    with pytest.raises(ValueError, match="sequence length"):
        Config.from_dict(config(), max_sequence_length=33)


@pytest.mark.parametrize("name", ["../outside.bin", "/tmp/outside.bin", "weights.txt"])
def test_weight_index_rejects_unsafe_shard_names(tmp_path, name):
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"shared.weight": name}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="shard name"):
        load_weight_index(tmp_path)


def test_stages_cover_each_layer_once():
    from families.nllb_moe.model import stage_ranges

    settings = Config.from_dict(config(encoder_layers=5), max_sequence_length=9)
    assert list(stage_ranges(settings.encoder)) == [(0, 2), (2, 4), (4, 5)]
    assert list(stage_ranges(settings.decoder)) == [(0, 3)]


def test_weight_archive_retains_fp32_mapped_tensor(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from families.nllb_moe.checkpoint import Weights

    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(
        {
            "valid": torch.arange(4, dtype=torch.float32),
            "wrong": torch.zeros(4, dtype=torch.float16),
        },
        tmp_path / shard,
    )
    load = torch.load
    calls = []

    def record_load(*args, **kwargs):
        calls.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", record_load)
    weights = Weights(tmp_path, {"valid": shard, "wrong": shard})
    assert weights.get("valid", (4,)).tolist() == [0.0, 1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="FP32"):
        weights.get("wrong", (4,))
    with pytest.raises(ValueError, match="shape"):
        weights.get("valid", (2, 2))
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": True}]


def test_omitted_reference_defaults_preserve_scaling_and_routing():
    defaults = config()
    for key in (
        "activation_function",
        "scale_embedding",
        "moe_token_dropout",
        "second_expert_policy",
        "moe_eval_capacity_token_fraction",
        "pad_token_id",
        "encoder_sparse_step",
        "decoder_sparse_step",
    ):
        del defaults[key]
    settings = Config.from_dict(defaults, max_sequence_length=9)
    assert settings.scale_embedding
    assert settings.expert_scale == 0.8
    assert settings.pad_id == 1
    assert settings.encoder.sparse_layers == (3,)
    assert settings.decoder.sparse_layers == ()


def test_explicit_scaling_values_override_reference_defaults():
    settings = Config.from_dict(
        config(scale_embedding=False, moe_token_dropout=0.0), max_sequence_length=9
    )
    assert not settings.scale_embedding
    assert settings.expert_scale == 1.0


def test_config_rejects_duplicate_model_types(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"model_type":"nllb","model_type":"nllb-moe"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate key"):
        load_json(path)


def test_index_rejects_duplicate_tensor_names(tmp_path):
    path = tmp_path / "pytorch_model.bin.index.json"
    path.write_text(
        '{"weight_map":{"shared.weight":"pytorch_model-00001-of-00002.bin",'
        '"shared.weight":"pytorch_model-00002-of-00002.bin"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate key"):
        load_weight_index(tmp_path)


@pytest.mark.parametrize(
    ("updates", "limit", "message"),
    [
        ({"vocab_size": 2**31}, 9, "vocabulary must fit int32"),
        ({"d_model": 2**31}, 9, "width and vocabulary must fit int32"),
        (
            {"vocab_size": 2**31 - 1, "pad_token_id": 2**31 - 4},
            9,
            "table dimensions must fit int32",
        ),
    ],
)
def test_build_rejects_dimensions_the_runtime_cannot_load(updates, limit, message):
    with pytest.raises(ValueError, match=message):
        Config.from_dict(config(**updates), max_sequence_length=limit)


@pytest.mark.parametrize("stack", ["encoder", "decoder"])
def test_stack_depth_is_bounded_before_allocating_sparse_layers(stack):
    with pytest.raises(ValueError, match=f"{stack} depth"):
        Config.from_dict(config(**{f"{stack}_layers": 25000, f"{stack}_sparse_step": 1}), 9)
