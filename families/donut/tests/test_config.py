# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.donut.config import _MODEL_FIELDS, _PROCESSOR_FIELDS, read_labels


@pytest.fixture
def checkpoint(tmp_path):
    labels = [f"class_{index}" for index in range(22)]
    model = dict(_MODEL_FIELDS, id2label=dict(enumerate(labels)),
                 label2id={label: index for index, label in enumerate(labels)})
    processor = dict(_PROCESSOR_FIELDS)
    return tmp_path, model, processor, labels


def write_metadata(path, model, processor):
    (path / "config.json").write_text(json.dumps(model), encoding="utf-8")
    (path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")


def test_reads_labels_in_numeric_id_order(checkpoint):
    path, model, processor, labels = checkpoint
    model["id2label"] = dict(reversed(list(model["id2label"].items())))
    write_metadata(path, model, processor)
    assert read_labels(path) == labels


@pytest.mark.parametrize("field", ["patch_size", "image_size", "qkv_bias", "label2id", "do_resize"])
def test_rejects_type_coercion(checkpoint, field):
    path, model, processor, _ = checkpoint
    if field == "label2id":
        model[field]["class_1"] = True
    elif field == "do_resize":
        processor[field] = 1
    else:
        model[field] = {"patch_size": 4.0, "image_size": [2560, 1920.0], "qkv_bias": 1}[field]
    write_metadata(path, model, processor)
    with pytest.raises(ValueError, match=field):
        read_labels(path)


@pytest.mark.parametrize("filename", ["config.json", "preprocessor_config.json"])
def test_rejects_duplicate_json_keys(checkpoint, filename):
    path, model, processor, _ = checkpoint
    write_metadata(path, model, processor)
    config = path / filename
    original = config.read_text(encoding="utf-8")
    config.write_text('{"hidden":{"same":0,"same":1},' + original[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_labels(path)
