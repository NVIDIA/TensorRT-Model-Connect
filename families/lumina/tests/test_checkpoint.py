# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from families.lumina.checkpoint import read_config
from families.lumina.model import build
from families.lumina.tokenizer_asset import TokenizerExportError, _added_token_ids
from tensorrt_model_connect.build import BuildRequest


@pytest.mark.parametrize(
    "config",
    ['{"width": 16.0}', '{"width": true}', '{"width": 16, "width": 16}', '{"width": null}', "[]"],
)
def test_configuration_values_are_strict(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(config)
    with pytest.raises(ValueError):
        read_config(path, {"width": 16})


def test_configuration_preserves_checkpoint_metadata(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"width": 16, "_class_name": "Model"}))
    assert read_config(path, {"width": 16})["_class_name"] == "Model"


@pytest.mark.parametrize(
    "options",
    [
        {"image_width": 512},
        {"max_sequence_length": 128},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"max_batch_size": 2},
        {"quantization": "nvfp4"},
        {"precision": "fp16"},
        {"video_num_frames": 1},
    ],
)
def test_unsupported_build_options_are_rejected(tmp_path, options):
    kwargs = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "bundle",
        family="lumina",
        task="text_to_image",
        precision="bf16",
    )
    request = BuildRequest(**(kwargs | options))
    with pytest.raises(ValueError, match="Lumina-Next"):
        build(request, None)


def test_lumina_rejects_dynamic_kv_cache_before_loading(tmp_path):
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "bundle",
                family="lumina",
                task="text_to_image",
                precision="bf16",
                dynamic_kv_cache=True,
            ),
            None,
        )


def test_rejects_added_control_without_native_special_token_mapping():
    pieces = [
        SimpleNamespace(piece=piece, type=kind)
        for piece, kind in (("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<unk>", 2), ("<extra>", 3))
    ]
    added = [
        {
            "id": index,
            "content": value.piece,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        }
        for index, value in enumerate(pieces)
    ]
    assert _added_token_ids(added[:4], pieces) == {0, 1, 2, 3}
    with pytest.raises(TokenizerExportError, match="unexpected Gemma added token"):
        _added_token_ids(added, pieces)


def test_gemma_rejects_tanh_in_effective_hidden_act(tmp_path):
    from families.lumina.checkpoint import TEXT_CONFIG

    path = tmp_path / "config.json"
    path.write_text(json.dumps(TEXT_CONFIG | {"hidden_act": "gelu_pytorch_tanh"}))
    with pytest.raises(ValueError, match="hidden_act"):
        read_config(path, TEXT_CONFIG)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("use_dynamic_shifting", True),
        ("use_karras_sigmas", True),
        ("use_exponential_sigmas", True),
        ("use_beta_sigmas", True),
        ("invert_sigmas", True),
        ("shift_terminal", 0.2),
        ("stochastic_sampling", True),
        ("time_shift_type", "linear"),
    ],
)
def test_lumina_rejects_unsupported_scheduler_options(tmp_path, field, value):
    from families.lumina.checkpoint import validate_scheduler

    path = tmp_path / "scheduler_config.json"
    base = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "shift": 1.0,
    }
    path.write_text(json.dumps(base))
    validate_scheduler(path)
    path.write_text(json.dumps(base | {field: value}))
    with pytest.raises(ValueError, match=field):
        validate_scheduler(path)


def test_fast_tokenizer_merge_rank_must_agree_with_sentencepiece():
    from families.lumina.tokenizer_asset import _validate_fast_model

    pieces = [
        SimpleNamespace(piece=piece, score=score)
        for piece, score in (("a", 0), ("b", 0), ("ab", -1), ("ba", -2))
    ]
    fast = {
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": {"a": 0, "b": 1, "ab": 2, "ba": 3},
            "merges": ["a b", "b a"],
        },
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
                "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]},
            },
        },
    }
    _validate_fast_model(fast, pieces)
    model = fast["model"]
    bos = fast["post_processor"]["special_tokens"]["<bos>"]
    sequence = fast["post_processor"]["single"][1]["Sequence"]
    for fields, key, invalid in (
        (model, "fuse_unk", 1),
        (model, "byte_fallback", 1.0),
        (model["vocab"], "a", 0.0),
        (bos, "ids", [2.0]),
        (sequence, "type_id", False),
    ):
        original = fields[key]
        fields[key] = invalid
        with pytest.raises(TokenizerExportError):
            _validate_fast_model(fast, pieces)
        fields[key] = original
    fast["model"]["merges"].reverse()
    with pytest.raises(TokenizerExportError, match="merges disagree"):
        _validate_fast_model(fast, pieces)


def test_gemma_rejects_control_piece_even_without_an_added_token():
    from families.lumina.tokenizer_asset import FlatBpePiece, _validate_piece_inventory

    pieces = (
        FlatBpePiece("<pad>", 0.0, 3),
        FlatBpePiece("<eos>", 0.0, 3),
        FlatBpePiece("<bos>", 0.0, 3),
        FlatBpePiece("<unk>", 0.0, 2),
        FlatBpePiece("<unused-control>", -1.0, 3),
    )
    ids = dict(unknown_id=3, bos_id=2, eos_id=1, pad_id=0, byte_fallback=False)
    _validate_piece_inventory(pieces[:4], **ids)
    with pytest.raises(TokenizerExportError, match="unsupported Gemma control piece"):
        _validate_piece_inventory(pieces, **ids)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("add_dummy_prefix", True),
        ("remove_extra_whitespaces", True),
        ("escape_whitespaces", False),
        ("treat_whitespace_as_suffix", True),
    ],
)
def test_sentencepiece_normalization_matches_fast_gemma(field, invalid):
    from families.lumina.tokenizer_asset import _validate_fast_normalization

    flags = dict(
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        escape_whitespaces=True,
        treat_whitespace_as_suffix=False,
    )
    _validate_fast_normalization(SimpleNamespace(**flags))
    with pytest.raises(TokenizerExportError, match="normalization disagrees"):
        _validate_fast_normalization(SimpleNamespace(**(flags | {field: invalid})))


@pytest.mark.parametrize(
    "overrides",
    [
        {"rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}},
        {"use_bidirectional_attention": True},
    ],
)
def test_text_encoder_rejects_unsupported_effective_settings(tmp_path, overrides):
    from families.lumina.checkpoint import TEXT_CONFIG, validate_text_encoder

    path = tmp_path / "config.json"
    path.write_text(json.dumps(TEXT_CONFIG))
    validate_text_encoder(path)
    path.write_text(json.dumps(TEXT_CONFIG | overrides))
    with pytest.raises(ValueError):
        validate_text_encoder(path)


def test_tokenizer_rejects_duplicate_json_keys_before_model_load(tmp_path):
    from families.lumina.tokenizer_asset import tokenizer_asset

    config = {"add_bos_token": True, "add_eos_token": True, "padding_side": "right"}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer.json").write_text('{"model": {"vocab": {"x": 0, "x": 1}}}')
    with pytest.raises(ValueError, match="duplicate JSON field"):
        tokenizer_asset(tmp_path)


@pytest.mark.parametrize("special_id", ["eos_id", "pad_id"])
def test_tokenizer_requires_eos_and_padding_ids(special_id):
    from families.lumina.tokenizer_asset import FlatBpePiece, _validate_piece_inventory

    ids = {"pad_id": 0, "eos_id": 1, "bos_id": 2, "unknown_id": 3}
    pieces = [
        FlatBpePiece("<pad>", 0, 3),
        FlatBpePiece("<eos>", 0, 3),
        FlatBpePiece("<bos>", 0, 3),
        FlatBpePiece("<unk>", 0, 2),
    ]
    pieces[ids[special_id]] = FlatBpePiece("a", 0, 1)
    ids[special_id] = -1
    with pytest.raises(TokenizerExportError, match="missing"):
        _validate_piece_inventory(pieces, byte_fallback=False, **ids)
