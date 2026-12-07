# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PLBART configuration and generation validation."""

import math

import pytest

from families.plbart.config import Config, read_object


MODEL = {
    "model_type": "plbart",
    "architectures": ["PLBartForConditionalGeneration"],
    "d_model": 16,
    "encoder_layers": 2,
    "decoder_layers": 1,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 2,
    "encoder_ffn_dim": 64,
    "decoder_ffn_dim": 32,
    "max_position_embeddings": 32,
    "vocab_size": 24,
    "activation_function": "gelu",
    "scale_embedding": True,
    "tie_word_embeddings": True,
    "is_encoder_decoder": True,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
    "forced_eos_token_id": 2,
    "num_hidden_layers": 2,
}


def test_parses_asymmetric_geometry_and_capacity():
    cfg = Config.parse(MODEL, None, 24)
    assert (cfg.encoder_layers, cfg.decoder_layers) == (2, 1)
    assert (cfg.encoder_heads, cfg.decoder_heads) == (4, 2)
    assert (cfg.encoder_ffn, cfg.decoder_ffn) == (64, 32)
    assert (cfg.capacity, cfg.default_new_tokens) == (24, 20)
    assert cfg.decoder_start_token_id == 0
    assert cfg.forced_eos_token_id == 2


def test_explicit_generation_config_defaults_and_overrides():
    cfg_default = Config.parse(MODEL, {}, None)
    assert cfg_default.forced_eos_token_id is None
    assert cfg_default.decoder_start_token_id == 0

    cfg_override = Config.parse(
        MODEL,
        {"decoder_start_token_id": 3, "forced_eos_token_id": 2, "max_length": 12},
        None,
    )
    assert cfg_override.decoder_start_token_id == 3
    assert cfg_override.forced_eos_token_id == 2
    assert cfg_override.default_new_tokens == 12

    cfg_pos_cap = Config.parse(MODEL, {"max_length": 32}, None)
    assert cfg_pos_cap.default_new_tokens == 31


def test_explicit_null_forced_eos_disables_it():
    cfg = Config.parse({**MODEL, "forced_eos_token_id": None}, None, None)
    assert cfg.forced_eos_token_id is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("encoder_layers", True),
        ("d_model", 16.0),
        ("d_model", 15),
        ("activation_function", "relu"),
        ("pad_token_id", None),
        ("scale_embedding", "true"),
        ("tie_word_embeddings", 1),
        ("is_encoder_decoder", False),
        ("is_decoder", True),
        ("num_hidden_layers", 3),
        ("dropout", math.nan),
        ("dropout", math.inf),
        ("unknown_field", 1),
        ("do_sample", True),
        ("num_beams", 4),
        ("length_penalty", 1.5),
    ],
)
def test_rejects_invalid_model_options(key, value):
    with pytest.raises(ValueError):
        Config.parse({**MODEL, key: value}, None, None)


def test_rejects_duplicate_json_keys_and_nul(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        read_object(dup)

    nul = tmp_path / "nul.json"
    nul.write_bytes(b'{"a": 1}\x00')
    with pytest.raises(ValueError, match="NUL"):
        read_object(nul)
