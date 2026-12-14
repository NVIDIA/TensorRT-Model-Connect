# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from math import prod

import pytest

from families.focalnet.checkpoint import read_metadata, weight_shapes


def test_focal_modulation_tensor_shapes():
    shapes = weight_shapes()
    block = "focalnet.encoder.stages.0.layers.0.modulation"
    assert shapes[f"{block}.projection_in.weight"] == (195, 96)
    assert shapes[f"{block}.focal_layers.0.0.weight"] == (96, 1, 3, 3)
    assert shapes[f"{block}.focal_layers.1.0.weight"] == (96, 1, 5, 5)
    assert f"{block}.focal_layers.0.0.bias" not in shapes
    assert shapes["focalnet.encoder.stages.0.downsample.projection.weight"] == (
        192,
        96,
        2,
        2,
    )
    assert shapes["classifier.weight"] == (1000, 768)
    assert sum(prod(shape) for shape in shapes.values()) == 28_427_116


@pytest.fixture
def metadata_files(tmp_path):
    config = {
        "architectures": ["FocalNetForImageClassification"],
        "model_type": "focalnet",
        "id2label": {str(index): f"class {index}" for index in range(1000)},
    }
    processor = {
        "image_processor_type": "BitImageProcessor",
        "resample": 2,
        "size": {"shortest_edge": 256},
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }

    def write(config_overrides=None, processor_overrides=None, omit_processor_key=None):
        (tmp_path / "config.json").write_text(
            json.dumps(config | (config_overrides or {})), encoding="utf-8"
        )
        processor_config = processor | (processor_overrides or {})
        processor_config.pop(omit_processor_key, None)
        (tmp_path / "preprocessor_config.json").write_text(
            json.dumps(processor_config), encoding="utf-8"
        )
        return tmp_path

    return write


def test_accepts_omitted_fields_with_matching_reference_defaults(metadata_files):
    model_dir = metadata_files()
    assert read_metadata(model_dir)["labels"][999] == "class 999"


_UNSUPPORTED_CONFIG = {
    "use_conv_embed": (True, 0),
    "use_layerscale": (True, 0),
    "use_post_layernorm": (True, 0),
    "use_post_layernorm_in_modulation": (True, 0),
    "normalize_modulator": (True, 0),
    "embed_dim": (128, 96.0),
    "hidden_sizes": ([96, 192, 384, 768], [192.0, 384, 768, 768]),
    "depths": ([2, 2, 8, 2], [2.0, 2, 6, 2]),
    "focal_levels": ([1, 2, 2, 2], [2.0, 2, 2, 2]),
    "focal_windows": ([5, 3, 3, 3], [3.0, 3, 3, 3]),
    "num_channels": (1, 3.0),
    "patch_size": (2, 4.0),
    "image_size": (384, 224.0),
    "hidden_act": ("relu",),
    "layer_norm_eps": (1e-6,),
    "mlp_ratio": (2.0, 4),
}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field, invalid in _UNSUPPORTED_CONFIG.items()
        for value in (*invalid, None)
    ],
)
def test_rejects_explicit_unsupported_config(metadata_files, field, value):
    with pytest.raises(ValueError, match=field):
        read_metadata(metadata_files({field: value}))


@pytest.mark.parametrize("field", ["resample", "size", "image_mean", "image_std"])
def test_rejects_omitted_processor_defaults_that_change_pixels(metadata_files, field):
    with pytest.raises(ValueError, match=field):
        read_metadata(metadata_files(omit_processor_key=field))


def test_accepts_explicit_supported_metadata(metadata_files):
    config = {
        "use_conv_embed": False,
        "use_layerscale": False,
        "use_post_layernorm": False,
        "use_post_layernorm_in_modulation": False,
        "normalize_modulator": False,
        "embed_dim": 96,
        "hidden_sizes": [192, 384, 768, 768],
        "depths": [2, 2, 6, 2],
        "focal_levels": [2, 2, 2, 2],
        "focal_windows": [3, 3, 3, 3],
        "num_channels": 3,
        "patch_size": 4,
        "image_size": 224,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
        "mlp_ratio": 4.0,
    }
    processor = {
        "do_resize": True,
        "do_center_crop": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
        "crop_size": {"height": 224, "width": 224},
        "rescale_factor": 1 / 255,
    }
    assert read_metadata(metadata_files(config, processor)) == read_metadata(metadata_files())


_UNSUPPORTED_PROCESSOR = {
    "image_processor_type": ("CLIPImageProcessor",),
    "do_resize": (False, 1),
    "do_center_crop": (False, 1),
    "do_rescale": (False, 1),
    "do_normalize": (False, 1),
    "do_convert_rgb": (False, 1),
    "crop_size": ({"height": 192, "width": 192}, {"height": 224.0, "width": 224}),
    "size": ({"shortest_edge": 224}, {"shortest_edge": 256.0}),
    "resample": (3, 2.0),
    "rescale_factor": (1 / 127,),
    "image_mean": ([0.5, 0.5, 0.5],),
    "image_std": ([0.5, 0.5, 0.5],),
}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field, invalid in _UNSUPPORTED_PROCESSOR.items()
        for value in (*invalid, None)
    ],
)
def test_rejects_explicit_unsupported_processor(metadata_files, field, value):
    with pytest.raises(ValueError, match=field):
        read_metadata(metadata_files(processor_overrides={field: value}))


@pytest.mark.parametrize("bad_key", ["00", "+1", " 1", "1000"])
def test_rejects_noncanonical_and_out_of_range_label_ids(metadata_files, bad_key):
    labels = {str(index): f"class {index}" for index in range(1000)}
    labels[bad_key] = labels.pop("1")
    with pytest.raises(ValueError, match="id2label"):
        read_metadata(metadata_files({"id2label": labels}))


@pytest.mark.parametrize("bad_label", [None, 3, "", "abc\0def"])
def test_rejects_malformed_labels(metadata_files, bad_label):
    labels = {str(index): f"class {index}" for index in range(1000)}
    labels["1"] = bad_label
    with pytest.raises(ValueError, match="id2label"):
        read_metadata(metadata_files({"id2label": labels}))


@pytest.mark.parametrize("bad_labels", [None, {"0": "missing every other class"}])
def test_rejects_incomplete_label_tables(metadata_files, bad_labels):
    with pytest.raises(ValueError, match="id2label"):
        read_metadata(metadata_files({"id2label": bad_labels}))


def test_rejects_duplicate_label_key_in_source_json(metadata_files):
    model_dir = metadata_files()
    config_path = model_dir / "config.json"
    content = config_path.read_text(encoding="utf-8")
    before = '"id2label": {'
    assert content.count(before) == 1
    config_path.write_text(content.replace(before, before + '"0": "duplicate", '), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key: 0"):
        read_metadata(model_dir)
