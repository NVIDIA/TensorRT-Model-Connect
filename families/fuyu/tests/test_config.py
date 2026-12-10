# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.fuyu.config import FuyuConfig, processor_shape, read_json, validate_generation_config


def checkpoint_config():
    return {
        "architectures": ["FuyuForCausalLM"],
        "model_type": "fuyu",
        "text_config": {"model_type": "persimmon"},
        "torch_dtype": "bfloat16",
        "hidden_size": 4096,
        "rope_theta": 25000.0,
        "rope_scaling": None,
        "eos_token_id": 71013,
    }


def test_original_layout_uses_persimmon_defaults():
    config = FuyuConfig.from_json(checkpoint_config())
    assert config.width == 4096
    assert config.heads == 64
    assert config.rotary_width == 32
    assert config.layers == 36
    assert config.capacity == 16384
    assert config.patch_values == 2700


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_attention_heads", 63),
        ("num_hidden_layers", True),
        ("hidden_size", 4096.0),
        ("layer_norm_eps", float("nan")),
        ("layer_norm_eps", 1e-100),
        ("rope_theta", 0),
        ("qk_layernorm", False),
        ("rope_scaling", {"type": "linear", "factor": 2}),
        ("hidden_act", "relu"),
        ("tie_word_embeddings", True),
        ("num_channels", 1),
        ("text_config", None),
        ("text_config", {"model_type": "persimmon", "hidden_size": 2048}),
    ],
)
def test_rejects_unsupported_or_inconsistent_checkpoint_fields(field, value):
    with pytest.raises(ValueError):
        FuyuConfig.from_json(dict(checkpoint_config(), **{field: value}))


def test_json_rejects_duplicate_fields(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"model_type": "fuyu", "model_type": "persimmon"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_json(path)
    path.write_text(json.dumps(checkpoint_config()), encoding="utf-8")
    assert read_json(path)["model_type"] == "fuyu"


def test_eos_matches_reference_default_and_explicit_checkpoint_id():
    raw = checkpoint_config()
    assert FuyuConfig.from_json(raw).eos == 71013
    del raw["eos_token_id"]
    assert FuyuConfig.from_json(raw).eos == 2


def test_generation_config_rejects_options_native_cannot_honor():
    config = FuyuConfig.from_json(checkpoint_config())
    validate_generation_config({"eos_token_id": 71013, "bos_token_id": 1, "do_sample": False}, config)
    with pytest.raises(ValueError, match="suppress_tokens"):
        validate_generation_config({"eos_token_id": 71013, "suppress_tokens": [12]}, config)
    with pytest.raises(ValueError, match="do_sample"):
        validate_generation_config({"do_sample": True}, config)
    with pytest.raises(ValueError, match="eos_token_id"):
        validate_generation_config({"eos_token_id": 2}, config)


def test_rope_theta_matches_reference_default_and_explicit_checkpoint_value():
    raw = checkpoint_config()
    assert FuyuConfig.from_json(raw).theta == 25000.0
    del raw["rope_theta"]
    assert FuyuConfig.from_json(raw).theta == 10000.0


def test_processor_patch_size_defaults_independently_of_the_model():
    assert processor_shape({}, 30) == (1080, 1920)
    with pytest.raises(ValueError, match="processor patch size"):
        processor_shape({}, 2)
    assert processor_shape({"patch_size": {"height": 2, "width": 2}}, 2) == (1080, 1920)


def test_processor_explicit_size_overrides_legacy_defaults():
    assert processor_shape({"size": {"height": 720, "width": 1260}}, 30) == (720, 1260)
    with pytest.raises(ValueError, match="size"):
        processor_shape({"size": {"height": 720, "width": 1260}, "target_width": 1920}, 30)
    with pytest.raises(ValueError, match="height"):
        processor_shape({"size": {"height": 720.0, "width": 1260}}, 30)


def test_legacy_model_generation_settings_reject_logits_filters():
    raw = checkpoint_config()
    config = FuyuConfig.from_json(raw)
    validate_generation_config(raw, config, from_model_config=True)
    with pytest.raises(ValueError, match="suppress_tokens"):
        validate_generation_config(dict(raw, suppress_tokens=[12]), config, from_model_config=True)
    with pytest.raises(ValueError, match="forced_eos_token_id"):
        validate_generation_config(dict(raw, text_config={"forced_eos_token_id": 2}), config, from_model_config=True)
