# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.fsmt.config import Config


GENERATION = {
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 2,
    "forced_eos_token_id": 2,
}
MODEL = {
    **GENERATION,
    "model_type": "fsmt",
    "architectures": ["FSMTForConditionalGeneration"],
    "langs": ["en", "de"],
    "d_model": 16,
    "max_position_embeddings": 32,
    "encoder_layers": 2,
    "decoder_layers": 1,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 2,
    "encoder_ffn_dim": 64,
    "decoder_ffn_dim": 32,
    "src_vocab_size": 19,
    "tgt_vocab_size": 19,
    "scale_embedding": True,
    "tie_word_embeddings": True,
}


def test_profile_keeps_asymmetric_encoder_decoder_geometry():
    config = Config.parse(MODEL, {**GENERATION, "num_beams": 5, "max_length": 30}, 24)
    assert (config.encoder_heads, config.decoder_heads) == (4, 2)
    assert (config.encoder_ffn, config.decoder_ffn) == (64, 32)
    assert (config.source_vocab, config.target_vocab) == (19, 19)
    assert (config.capacity, config.default_new_tokens, config.beams) == (24, 24, 5)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("encoder_layers", True),
        ("d_model", 16.0),
        ("d_model", 15),
        ("activation_function", "gelu"),
        ("pad_token_id", None),
        ("tie_word_embeddings", "true"),
        ("tgt_vocab_size", 20),
    ],
)
def test_rejects_invalid_or_unsupported_architecture(key, value):
    with pytest.raises(ValueError, match=key):
        Config.parse({**MODEL, key: value}, None, None)


@pytest.mark.parametrize("generation", [{"num_beams": 0}, {"max_length": 1}, {"do_sample": True}])
def test_rejects_unsupported_generation(generation):
    with pytest.raises(ValueError):
        Config.parse(MODEL, {**GENERATION, **generation}, None)


@pytest.mark.parametrize("overrides", [{"do_sample": True}, {"num_return_sequences": 2}])
def test_rejects_unsupported_generation_in_model_config(overrides):
    with pytest.raises(ValueError, match=next(iter(overrides))):
        Config.parse({**MODEL, **overrides}, None, None)


def test_explicit_generation_file_uses_reference_defaults_and_requires_decoder_tokens():
    config = Config.parse({**MODEL, "num_beams": 5, "max_length": 31}, GENERATION, None)
    assert (config.beams, config.default_new_tokens) == (1, 20)
    with pytest.raises(ValueError, match="decoder_start_token_id"):
        Config.parse(MODEL, {}, None)


@pytest.mark.parametrize("option", ["min_length", "no_repeat_ngram_size", "max_new_tokens"])
def test_rejects_unsupported_inherited_generation_options(option):
    with pytest.raises(ValueError, match=option):
        Config.parse({**MODEL, option: 2}, None, None)


@pytest.mark.parametrize("saved_length, expected", [(30, 30), (32, 31), (20, 20)])
def test_saved_generation_limit_matches_implicit_transformers_generation(saved_length, expected):
    config = Config.parse(MODEL, {**GENERATION, "max_length": saved_length}, None)
    assert config.default_new_tokens == expected
