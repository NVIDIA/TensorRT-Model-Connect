# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.pegasus_x.config import Config, sinusoidal_positions


def metadata(**overrides):
    return {
        "model_type": "pegasus_x",
        "architectures": ["PegasusXForConditionalGeneration"],
        "d_model": 8,
        "vocab_size": 32,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 16,
        "decoder_ffn_dim": 16,
        "max_position_embeddings": 32,
        "block_size": 8,
        "num_global_tokens": 3,
        "stagger_local_blocks": True,
        "scale_embedding": True,
        "activation_function": "relu",
        "decoder_start_token_id": 0,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "forced_eos_token_id": 1,
        **overrides,
    }


def test_position_frequency_includes_both_endpoints():
    table = sinusoidal_positions(3, 8)
    np.testing.assert_allclose(table[0], [0] * 4 + [1] * 4)
    angles = np.array([1.0, 10 ** (-4 / 3), 10 ** (-8 / 3), 1e-4], dtype=np.float32)
    np.testing.assert_allclose(
        table[2], np.concatenate([np.sin(2 * angles), np.cos(2 * angles)]), rtol=1e-6, atol=1e-8
    )


def test_block_geometry_keeps_user_capacity_separate_from_tensor_length():
    cfg = Config.parse(metadata(), source_limit=9)
    assert cfg.source_limit == 9
    assert cfg.source_rows == 16
    assert cfg.decoder_limit == 32
    assert [cfg.stagger(i) for i in range(4)] == [0, 4, 0, 4]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "pegasus"},
        {"block_size": 7},
        {"d_model": 6, "encoder_attention_heads": 4},
        {"decoder_start_token_id": True},
        {"activation_function": "gelu"},
        {"forced_eos_token_id": 32},
        {"num_global_tokens": 0},
    ],
)
def test_incompatible_geometry_is_rejected(overrides):
    with pytest.raises(ValueError):
        Config.parse(metadata(**overrides), source_limit=None)


def test_optional_fields_use_pegasus_x_defaults():
    config = Config.parse(
        {
            "model_type": "pegasus_x",
            "architectures": ["PegasusXForConditionalGeneration"],
            "activation_function": "relu",
        },
        source_limit=None,
    )
    assert (config.block_size, config.global_tokens, config.stagger_blocks) == (512, 32, True)
    assert (config.embedding_scale, config.pad_id, config.eos_id, config.forced_eos_id) == (
        32.0,
        0,
        1,
        1,
    )


def test_generation_config_overrides_checkpoint_start_and_forced_eos():
    config = Config.parse(
        metadata(), None, {"decoder_start_token_id": 3, "forced_eos_token_id": None}
    )
    assert (config.start_id, config.forced_eos_id) == (3, None)
    with pytest.raises(ValueError, match="must match"):
        Config.parse(metadata(), None, {"eos_token_id": 2})


def test_missing_untied_embeddings_are_rejected():
    from families.pegasus_x.model import complete_embeddings

    shared = np.ones((32, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="Missing"):
        complete_embeddings({"model.shared.weight": shared}, tied=False)
    weights = {"model.shared.weight": shared}
    complete_embeddings(weights, tied=True)
    assert weights["lm_head.weight"] is shared


def test_mismatched_tokenizer_is_rejected_before_compilation(tmp_path):
    import json
    from families.pegasus_x.model import load_tokenizer

    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps({"model": {"type": "Unigram", "unk_id": 0, "vocab": [["<pad>", 0.0]]}})
    )
    with pytest.raises(ValueError, match="vocabulary"):
        load_tokenizer(path, Config.parse(metadata(), None))


def test_duplicate_checkpoint_keys_raise():
    from families.pegasus_x.model import parse_object

    with pytest.raises(ValueError, match="Duplicate.*eos_token_id"):
        parse_object('{"eos_token_id": 1, "eos_token_id": 3}')


def test_tied_checkpoint_copies_must_agree():
    from families.pegasus_x.model import complete_embeddings

    with pytest.raises(ValueError, match="Inconsistent tied"):
        complete_embeddings(
            {"model.shared.weight": np.ones(2), "lm_head.weight": np.zeros(2)}, tied=True
        )


def test_incomplete_checkpoint_weights_fail_preflight():
    from families.pegasus_x.model import expected_parameters, validate_parameters

    config = Config.parse(metadata(), None)
    shapes = expected_parameters(config)
    weights = {name: np.empty(shape, dtype=np.float32) for name, shape in shapes.items()}
    validate_parameters(weights, config)
    weights["model.decoder.layers.0.self_attn.k_proj.bias"] = np.empty(config.width)
    with pytest.raises(ValueError, match="unexpected"):
        validate_parameters(weights, config)


def test_tokenizer_unknown_id_is_required(tmp_path):
    import json
    from families.pegasus_x.model import load_tokenizer

    data = {"model": {"type": "Unigram", "vocab": [["x", 0.0]] * 32}}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="tokenizer"):
        load_tokenizer(path, Config.parse(metadata(), None))


@pytest.mark.parametrize("encoded", ["AAAA", "%%%%", "AAAAAA==", None])
def test_tokenizer_rejects_invalid_precompiled_charsmap(encoded):
    import base64
    import struct

    from families.pegasus_x.model import validate_tokenizer

    config = Config.parse(metadata(vocab_size=3, forced_eos_token_id=1), None)
    metaspace = {"type": "Metaspace", "replacement": "▁"}
    data = {
        "model": {
            "type": "Unigram",
            "vocab": [["<pad>", 0], ["</s>", 0], ["<unk>", 0]],
            "unk_id": 2,
        },
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Precompiled", "precompiled_charsmap": encoded},
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
            ],
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "WhitespaceSplit"}, metaspace],
        },
        "decoder": metaspace,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"ids": [1]}},
        },
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True, "normalized": False},
            {"id": 1, "content": "</s>", "special": True, "normalized": False},
        ],
    }
    if encoded is None:
        data["normalizer"]["normalizers"][0]["precompiled_charsmap"] = base64.b64encode(
            struct.pack("<II", 1024, 1024) + bytes(1021)
        ).decode("ascii")
        validate_tokenizer(data, config)
        data["model"]["vocab"][-1][0] = "<pad>"
        with pytest.raises(ValueError, match="added token"):
            validate_tokenizer(data, config)
    else:
        with pytest.raises(ValueError, match="charsmap"):
            validate_tokenizer(data, config)


def test_foreign_testcase_only_selection_does_not_create_a_local_failure():
    from types import SimpleNamespace

    from families.pegasus_x.tests.test_e2e import pytest_generate_tests

    options = {
        "--e2e-model": [],
        "--e2e-models-file": None,
        "--e2e-testcase": ["other-family-case"],
    }
    selections = []

    def parametrize(name, values):
        assert name == "case_name"
        selections.extend(values)

    metafunc = SimpleNamespace(
        fixturenames=["case_name"],
        config=SimpleNamespace(getoption=options.__getitem__),
        parametrize=parametrize,
    )
    pytest_generate_tests(metafunc)
    assert selections == []
    options["--e2e-model"] = ["pegasus_x"]
    with pytest.raises(pytest.UsageError, match="No PEGASUS-X case"):
        pytest_generate_tests(metafunc)
    options["--e2e-model"] = []
    options["--e2e-testcase"] = ["pegasus-x-large-riverside-librar"]
    with pytest.raises(pytest.UsageError, match="No PEGASUS-X case"):
        pytest_generate_tests(metafunc)


@pytest.mark.parametrize(
    "unit, pool", [(0, b"x"), (0x80000001, b"\0"), (1 << 20, b"\0"), (256 | 1024, b"\0")]
)
def test_precompiled_charsmap_rejects_invalid_trie_or_pool(unit, pool):
    import base64
    import struct

    from families.pegasus_x.model import validate_charsmap

    payload = struct.pack("<III", 1024, 1024, unit) + bytes(1016) + pool
    with pytest.raises(ValueError, match="charsmap"):
        validate_charsmap(base64.b64encode(payload).decode("ascii"))
