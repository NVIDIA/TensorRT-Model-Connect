# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest

from families.convnextv2.checkpoint import read_metadata, weight_shapes


@pytest.fixture
def metadata(tmp_path):
    config = {
        "model_type": "convnextv2",
        "architectures": ["ConvNextV2ForImageClassification"],
        "num_channels": 3,
        "num_stages": 4,
        "patch_size": 4,
        "hidden_act": "gelu",
        "hidden_sizes": [128, 256, 512, 1024],
        "depths": [3, 3, 27, 3],
        "layer_norm_eps": 1e-12,
        "id2label": {str(i): f"class {i}" for i in range(1000)},
    }
    processor = {
        "image_processor_type": "ConvNextImageProcessor",
        "size": {"shortest_edge": 384},
        "resample": 3,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "rescale_factor": 1 / 255,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    return tmp_path, config, processor


def write_metadata(path, config, processor):
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")


def test_checkpoint_layout(metadata):
    path, config, processor = metadata
    write_metadata(path, config, processor)
    result = read_metadata(path)
    assert result["labels"] == [f"class {i}" for i in range(1000)]
    shapes = weight_shapes()
    assert len(shapes) == 380
    assert shapes["convnextv2.encoder.stages.0.layers.0.grn.weight"] == (1, 1, 1, 512)
    assert shapes["convnextv2.encoder.stages.2.layers.26.pwconv2.weight"] == (512, 2048)
    assert shapes["classifier.weight"] == (1000, 1024)


@pytest.mark.parametrize(
    ("source", "key", "value"),
    [
        ("config", "patch_size", 4.0),
        ("config", "hidden_sizes", [128, 256, 512, 512]),
        ("config", "layer_norm_eps", 1e-6),
        ("config", "id2label", {"000": "wrong"}),
        ("processor", "size", {"shortest_edge": 224}),
        ("processor", "do_normalize", 1),
        ("processor", "image_std", [1e-50, 1.0, 1.0]),
        ("processor", "image_mean", [float("nan"), 0.0, 0.0]),
    ],
)
def test_unsupported_checkpoint_metadata_is_rejected(metadata, source, key, value):
    path, config, processor = metadata
    config, processor = copy.deepcopy((config, processor))
    (config if source == "config" else processor)[key] = value
    write_metadata(path, config, processor)
    with pytest.raises(ValueError, match=key):
        read_metadata(path)
