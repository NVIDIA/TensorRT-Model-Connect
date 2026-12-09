# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.blenderbot_small.config import Config
from families.blenderbot_small.weights import LM_HEAD, SHARED_EMBEDDING, load_weights, weight_shapes


def _config():
    return {
        "model_type": "blenderbot-small",
        "architectures": ["BlenderbotSmallForConditionalGeneration"],
        "d_model": 4,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "encoder_ffn_dim": 8,
        "decoder_ffn_dim": 8,
        "max_position_embeddings": 8,
        "vocab_size": 16,
    }


def test_position_table_starts_at_zero_and_has_no_extra_rows():
    config = Config.parse(_config(), None, None)
    shapes = weight_shapes(config)
    for tower in ("encoder", "decoder"):
        assert shapes[f"model.{tower}.embed_positions.weight"] == (8, 4)


def test_generation_config_and_decoder_start_are_resolved():
    config = Config.parse(
        {**_config(), "max_length": 4, "no_repeat_ngram_size": 2},
        {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_length": 6,
            "min_length": 3,
            "forced_eos_token_id": None,
        },
        8,
    )
    assert config.decoder_start_token_id == 1
    assert config.default_new_tokens == 5
    assert config.min_length == 3
    assert config.no_repeat_ngram_size == 0
    assert config.forced_eos_token_id is None


def test_conflicting_tied_weights_fail(tmp_path):
    import torch

    config = Config.parse(_config(), None, None)
    state = {key: torch.zeros(shape) for key, shape in weight_shapes(config).items()}
    state[SHARED_EMBEDDING] = torch.zeros((16, 4))
    state[LM_HEAD] = torch.ones((16, 4))
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="differs from the tied embedding"):
        load_weights(tmp_path, config)


def test_nonfinite_checkpoint_fails(tmp_path):
    import torch

    config = Config.parse(_config(), None, None)
    state = {key: torch.zeros(shape) for key, shape in weight_shapes(config).items()}
    embeddings = torch.zeros((16, 4))
    embeddings[0, 0] = float("inf")
    state[SHARED_EMBEDDING] = embeddings
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="non-finite weights"):
        load_weights(tmp_path, config)


def test_model_generation_options_used_when_no_generation_file():
    config = Config.parse({**_config(), "no_repeat_ngram_size": 3}, None, 8)
    assert config.no_repeat_ngram_size == 3


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("repetition_penalty", 1.2),
        ("encoder_repetition_penalty", 1.2),
        ("encoder_no_repeat_ngram_size", 2),
        ("forced_bos_token_id", 4),
        ("bad_words_ids", [[8]]),
        ("suppress_tokens", [3]),
        ("begin_suppress_tokens", [3]),
        ("exponential_decay_length_penalty", [3, 1.2]),
        ("num_return_sequences", 2),
        ("do_sample", True),
        ("sequence_bias", {"8": 1}),
        ("max_new_tokens", 2),
        ("min_new_tokens", 2),
        ("stop_strings", ["test"]),
        ("max_time", 3.0),
    ],
)
def test_unsupported_greedy_processors_fail_before_build(name, value):
    with pytest.raises(ValueError, match=f"Unsupported BlenderBot Small generation option {name}"):
        Config.parse(_config(), {"bos_token_id": 1, "eos_token_id": 2, name: value}, None)


def test_separate_generation_file_requires_eos():
    with pytest.raises(ValueError, match="must define eos_token_id"):
        Config.parse(_config(), {"bos_token_id": 1}, 8)


@pytest.mark.parametrize("value", [{}, {"forced_eos_token_id": None}])
def test_raw_model_generation_config_does_not_invent_forced_eos(value):
    from transformers import GenerationConfig

    model = {**_config(), "eos_token_id": 2, **value}
    config = Config.parse(model, None, 8)
    reference = GenerationConfig.from_model_config(model)
    assert config.forced_eos_token_id == reference.forced_eos_token_id is None


@pytest.mark.parametrize(
    "option", ["forced_decoder_ids", "watermarking_config", "unexpected_option"]
)
def test_generation_file_rejects_unknown_option(option):
    policy = {"bos_token_id": 1, "eos_token_id": 2, option: True}
    with pytest.raises(ValueError, match=option):
        Config.parse(_config(), policy, 8)


def test_checkpoint_beam_defaults_are_compatible_with_explicit_greedy_policy():
    config = Config.parse(
        _config(),
        {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "num_beams": 10,
            "length_penalty": 0.65,
            "_from_model_config": True,
            "transformers_version": "4.27.0.dev0",
            "max_length": 6,
        },
        8,
    )
    assert config.default_new_tokens == 5


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("forced_decoder_ids", [[1, 4]]),
        ("watermarking_config", {"bias": 2.0}),
        ("num_beam_groups", 2),
        ("diversity_penalty", 0.5),
        ("renormalize_logits", True),
        ("do_sample", 0),
        ("num_return_sequences", True),
        ("num_return_sequences", 1.0),
    ],
)
def test_legacy_model_config_rejects_unsupported_or_mistyped_generation_options(option, value):
    with pytest.raises(ValueError, match=option):
        Config.parse({**_config(), option: value}, None, 8)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("num_beams", "10"),
        ("num_beams", None),
        ("num_beams", -1),
        ("num_beams", True),
        ("length_penalty", float("nan")),
        ("length_penalty", True),
    ],
)
def test_invalid_beam_defaults_are_rejected(option, value):
    with pytest.raises(ValueError, match=option):
        Config.parse(_config(), {"bos_token_id": 1, "eos_token_id": 2, option: value}, 8)
