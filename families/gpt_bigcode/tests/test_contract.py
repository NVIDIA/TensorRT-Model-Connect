# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def config():
    return {
        "model_type": "gpt_bigcode",
        "architectures": ["GPTBigCodeForCausalLM"],
        "activation_function": "gelu_pytorch_tanh",
        "multi_query": True,
        "vocab_size": 256,
        "n_positions": 64,
        "n_embd": 32,
        "n_head": 4,
        "n_inner": 96,
        "n_layer": 1,
        "layer_norm_epsilon": 1e-5,
        "eos_token_id": 0,
    }


def test_compact_mqa_uses_linear_layout():
    from families.gpt_bigcode.config import parse_config
    from families.gpt_bigcode.weights import expected_shapes

    parsed = parse_config(config(), None)
    shapes = expected_shapes(parsed)
    assert parsed.eos_token_ids == (0,)
    assert shapes["transformer.h.0.attn.c_attn.weight"] == (48, 32)
    assert shapes["transformer.h.0.mlp.c_fc.weight"] == (96, 32)
    assert shapes["transformer.h.0.mlp.c_proj.weight"] == (32, 96)
    assert shapes["transformer.ln_f.weight"] == (32,)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_head", 3),
        ("multi_query", False),
        ("n_inner", 96.0),
        ("layer_norm_epsilon", 1e-100),
        ("add_cross_attention", True),
        ("tie_word_embeddings", False),
        ("eos_token_id", [0, 0]),
    ],
)
def test_incompatible_config_is_rejected(key, value):
    from families.gpt_bigcode.config import parse_config

    with pytest.raises(ValueError, match=key):
        parse_config({**config(), key: value}, None)


@pytest.mark.parametrize("dtype", ["F16", "BF16"])
def test_half_precision_weight_header_is_rejected(dtype):
    from families.gpt_bigcode.config import parse_config
    from families.gpt_bigcode.weights import check_header, expected_shapes

    parsed = parse_config(config(), None)
    header = {name: ("F32", shape) for name, shape in expected_shapes(parsed).items()}
    name = "transformer.h.0.attn.c_attn.weight"
    header[name] = (dtype, header[name][1])
    with pytest.raises(ValueError, match="F32"):
        check_header(header, parsed)


def test_specials_cannot_be_generated_by_ordinary_merges():
    from families.gpt_bigcode.tokenizer_contract import _check_merges

    with pytest.raises(ValueError, match="ordinary vocabulary"):
        _check_merges(["a b"], {"a": 0, "b": 1, "ab": 2}, {"ab"})


@pytest.mark.parametrize(
    ("field", "value"),
    [("repetition_penalty", 1.2), ("min_length", 3), ("forced_eos_token_id", 0), ("do_sample", 0)],
)
def test_generation_options_that_change_native_decoding_are_rejected(field, value):
    from families.gpt_bigcode.config import parse_config

    with pytest.raises(ValueError, match=field):
        parse_config(config(), {"eos_token_id": 0, field: value})


def test_neutral_generation_options_preserve_eos_zero():
    from families.gpt_bigcode.config import parse_config

    generation = {"eos_token_id": 0, "repetition_penalty": 1.0, "min_length": 0, "do_sample": False}
    assert parse_config(config(), generation).eos_token_ids == (0,)


def test_generation_controls_in_model_config_are_checked_when_the_file_is_absent():
    from families.gpt_bigcode.config import parse_config

    with pytest.raises(ValueError, match="bad_words_ids"):
        parse_config({**config(), "bad_words_ids": [[0]]}, None)


@pytest.mark.parametrize(
    ("field", "neutral", "unsupported"),
    [
        ("forced_decoder_ids", None, [[1, 5]]),
        ("exponential_decay_length_penalty", None, [5, 1.5]),
        ("num_beam_groups", 1, 2),
        ("diversity_penalty", 0.0, 0.3),
        ("length_penalty", 1.0, 1.5),
        ("typical_p", 1.0, 0.8),
        ("epsilon_cutoff", 0.0, 0.001),
        ("eta_cutoff", 0.0, 0.001),
        ("renormalize_logits", False, True),
        ("remove_invalid_values", False, True),
    ],
)
def test_generation_defaults_and_non_defaults_in_both_files(field, neutral, unsupported):
    from families.gpt_bigcode.config import parse_config

    assert parse_config(config(), {field: neutral}).vocab_size == 256
    assert parse_config({**config(), field: neutral}, None).vocab_size == 256
    with pytest.raises(ValueError, match=field):
        parse_config({**config(), field: unsupported}, None)
    with pytest.raises(ValueError, match=field):
        parse_config(config(), {field: unsupported})


def test_generation_metadata_only_changes_eos():
    from families.gpt_bigcode.config import parse_config

    generation = {
        "eos_token_id": 0,
        "pad_token_id": 3,
        "bos_token_id": 1,
        "_from_model_config": True,
        "transformers_version": "5.2.0",
    }
    assert parse_config(config(), generation).eos_token_ids == (0,)


def test_unknown_generation_option_is_rejected():
    from families.gpt_bigcode.config import parse_config

    with pytest.raises(ValueError, match="unsupported_decoding"):
        parse_config(config(), {"unsupported_decoding": True})


def test_model_config_cannot_hide_non_default_decoding_with_a_generation_file():
    from families.gpt_bigcode.config import parse_config

    raw = {**config(), "repetition_penalty": 1.2}
    generation = {"_from_model_config": True, "eos_token_id": 0}
    with pytest.raises(ValueError, match="repetition_penalty"):
        parse_config(raw, generation)


@pytest.mark.parametrize("target", ["vocab", "added_tokens"])
def test_tokenizer_signed_zero_is_rejected_before_bundle_build(target):
    import json

    from families.gpt_bigcode.tokenizer_contract import (
        _byte_alphabet,
        check_tokenizer,
        load_tokenizer,
    )

    vocab = dict(zip(_byte_alphabet(), range(1, 257), strict=True))
    vocab["<stop>"] = 0
    document = {
        "version": "1.0",
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": True},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            ],
        },
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {
                "id": 0,
                "content": "<stop>",
                "special": True,
                "lstrip": False,
                "rstrip": False,
                "single_word": False,
                "normalized": False,
            }
        ],
    }
    check_tokenizer(load_tokenizer(json.dumps(document).encode()), len(vocab))
    field = '"<stop>": 0' if target == "vocab" else '"id": 0'
    raw = json.dumps(document).replace(field, field[:-1] + "-0").encode()
    message = "contiguous vocabulary IDs" if target == "vocab" else "literal vocabulary specials"
    with pytest.raises(ValueError, match=message):
        check_tokenizer(load_tokenizer(raw), len(vocab))
