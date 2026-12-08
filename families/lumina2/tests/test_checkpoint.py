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
