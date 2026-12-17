# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.lumina2.checkpoint import ComponentWeights, _require, build_dimensions


@pytest.mark.parametrize(("height", "width", "length"), [(0, 32, 256), (31, 32, 256), (32, 32, 0), (32, 32, 257)])
def test_geometry_rejects_explicit_out_of_range_values(height, width, length):
    with pytest.raises(ValueError, match="image sides|sequence length"):
        build_dimensions(height, width, length)


def test_geometry_defaults_only_for_missing_fields():
    assert build_dimensions(None, 32, None) == (1024, 32, 256)


@pytest.mark.parametrize("value", ["2.5", "2.0", "true", "null"])
def test_config_requires_original_integer_type(tmp_path, value):
    (tmp_path / "config.json").write_text('{"patch_size": ' + value + '}', encoding="utf-8")
    with pytest.raises(ValueError, match="patch_size"):
        _require(tmp_path, "config.json", {"patch_size": 2})


def test_config_rejects_duplicate_keys(tmp_path):
    (tmp_path / "config.json").write_text('{"patch_size": 4, "patch_size": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate configuration key"):
        _require(tmp_path, "config.json", {"patch_size": 2})


@pytest.mark.parametrize(("array", "expected"), [
    (np.zeros((2, 3), dtype=np.float32), (3, 2)),
    (np.zeros((3, 2), dtype=np.float16), (3, 2)),
])
def test_validate_rejects_wrong_weight_header(tmp_path, array, expected):
    save_file({"matrix": array}, tmp_path / "model.safetensors")
    weights = ComponentWeights(tmp_path, "model")
    with pytest.raises(ValueError, match="matrix must have FP32 shape"):
        weights.validate({"matrix": expected})


@pytest.mark.parametrize("path", ["../model.safetensors", r"..\model.safetensors", "/tmp/model.safetensors"])
def test_weight_index_is_confined_to_the_component(tmp_path, path):
    index = json.dumps({"weight_map": {"matrix": path}})
    (tmp_path / "model.safetensors.index.json").write_text(index, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid safetensors shard filename"):
        ComponentWeights(tmp_path, "model")


def test_explicit_null_is_not_resolved_using_a_reference_default(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    _require(tmp_path, "config.json", {"patch_size": 2}, defaults={"patch_size": 2})
    config.write_text('{"patch_size": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="patch_size"):
        _require(tmp_path, "config.json", {"patch_size": 2}, defaults={"patch_size": 2})


@pytest.mark.parametrize(("data", "diagnostic"), [
    (b'{"version":"2.0"}', "version 1.0"),
    (b'{"version":"1.0"}\x00', "section size or contents"),
    (json.dumps({
        "version": "1.0",
        "model": {
            "type": "BPE", "dropout": None, "unk_token": "<unk>",
            "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": 1, "byte_fallback": True, "ignore_merges": False,
        },
    }).encode(), "BPE model"),
])
def test_tokenizer_rejects_unsupported_metadata(data, diagnostic):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    with pytest.raises(ValueError, match=diagnostic):
        validate_tokenizer(data)


@pytest.fixture
def usable_tokenizer():
    vocab = {key: index for index, key in enumerate(("<pad>", "<eos>", "<bos>", "<unk>"))}
    pieces = ["\t" if byte == 9 else f"<0x{byte:02X}>" for byte in range(256)]
    pieces.extend(("a", "b", "ab"))
    vocab.update({piece: index for index, piece in enumerate(pieces, start=len(vocab))})
    vocab.update({f"unused{index}": index for index in range(len(vocab), 256000)})
    return {
        "version": "1.0",
        "model": {
            "type": "BPE", "dropout": None, "unk_token": "<unk>",
            "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
            "vocab": vocab, "merges": ["a b"],
        },
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {
            "type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}},
        },
        "added_tokens": [],
    }


@pytest.mark.parametrize("malformation", ["empty_piece", "non_object"])
def test_tokenizer_rejects_vocabulary_the_loader_cannot_open(usable_tokenizer, malformation):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    validate_tokenizer(json.dumps(usable_tokenizer).encode())
    vocab = usable_tokenizer["model"]["vocab"]
    if malformation == "empty_piece":
        vocab[""] = vocab.pop("unused255999")
    else:
        usable_tokenizer["model"]["vocab"] = list(vocab)
    with pytest.raises(ValueError, match="invalid Gemma vocabulary"):
        validate_tokenizer(json.dumps(usable_tokenizer).encode())


@pytest.mark.parametrize("setting", ["type_id", "bos_id", "processor", "special_tokens"])
def test_tokenizer_rejects_malformed_post_processor(usable_tokenizer, setting):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    processor = usable_tokenizer["post_processor"]
    if setting == "type_id":
        processor["single"][0]["SpecialToken"]["type_id"] = False
    elif setting == "bos_id":
        processor["special_tokens"]["<bos>"]["ids"] = [2.0]
    elif setting == "processor":
        usable_tokenizer["post_processor"] = []
    else:
        processor["special_tokens"] = []
    with pytest.raises(ValueError, match="post-processing"):
        validate_tokenizer(json.dumps(usable_tokenizer).encode())


def test_tokenizer_rejects_merge_with_more_than_two_pieces(usable_tokenizer):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    vocab = usable_tokenizer["model"]["vocab"]
    for index, piece in enumerate(("c", "b c", "ab c"), start=255997):
        vocab[piece] = vocab.pop(f"unused{index}")
    usable_tokenizer["model"]["merges"] = ["a b c"]
    with pytest.raises(ValueError, match="invalid Gemma BPE merge rule"):
        validate_tokenizer(json.dumps(usable_tokenizer).encode())


@pytest.mark.parametrize("field", ["normalizer", "pre_tokenizer", "post_processor", "added_tokens"])
def test_tokenizer_rejects_missing_required_sections(usable_tokenizer, field):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    del usable_tokenizer[field]
    with pytest.raises(ValueError, match="Gemma BPE|Gemma added token"):
        validate_tokenizer(json.dumps(usable_tokenizer).encode())


@pytest.mark.parametrize("item", [None, {}, {"content": "<bos>"}])
def test_tokenizer_rejects_malformed_added_token(usable_tokenizer, item):
    from families.lumina2.tokenizer_asset import validate_tokenizer

    usable_tokenizer["added_tokens"] = [item]
    with pytest.raises(ValueError, match="invalid Gemma added token"):
        validate_tokenizer(json.dumps(usable_tokenizer).encode())
