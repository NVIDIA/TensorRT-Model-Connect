# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.conditional_detr.checkpoint import read_config


def _write_config(tmp_path, **overrides):
    config = {
        "model_type": "conditional_detr",
        "architectures": ["ConditionalDetrForObjectDetection"],
        "use_timm_backbone": True,
        "backbone": "resnet50",
        "num_channels": 3,
        "position_embedding_type": "sine",
        "activation_function": "relu",
        "d_model": 256,
        "num_queries": 300,
        "id2label": {"0": "bag", "1": "bottom"},
        "encoder_layers": 6,
        "decoder_layers": 6,
        "encoder_attention_heads": 8,
        "decoder_attention_heads": 8,
        "encoder_ffn_dim": 2048,
        "decoder_ffn_dim": 2048,
        **overrides,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    processor = {
        "size": {"shortest_edge": 800, "longest_edge": 1333},
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "do_resize": True,
        "do_normalize": True,
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "resample": 2,
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")


def test_reads_native_detection_config(tmp_path):
    _write_config(tmp_path)
    config = read_config(tmp_path)
    assert config.num_classes == 2
    assert config.num_queries == 300
    assert config.preprocessing["longest_edge"] == 1333


@pytest.mark.parametrize(
    "overrides",
    [
        {"architectures": ["ConditionalDetrForSegmentation"]},
        {"use_timm_backbone": False},
        {"dilation": True},
        {"backbone_kwargs": {"output_stride": 16}},
        {"backbone_kwargs": {"output_stride": 32.0}},
        {"backbone_kwargs": {"in_chans": 3.0}},
        {"backbone_kwargs": {"out_indices": [1.0, 2, 3, 4]}},
        {"num_channels": None},
        {"d_model": None},
        {"num_labels": 2.0},
        {"id2label": {"0": "bag"}, "num_labels": True},
        {"auxiliary_loss": True},
        {"position_embedding_type": "learned"},
        {"decoder_attention_heads": 7},
        {"id2label": {"0": "bag", "2": "bottom"}},
    ],
)
def test_rejects_configuration_the_graph_cannot_represent(tmp_path, overrides):
    _write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        read_config(tmp_path)


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_native_build_rejects_other_precisions(precision):
    from types import SimpleNamespace

    from families.conditional_detr.model import build

    request = SimpleNamespace(task="image_to_boxes", backend="trt", precision=precision)
    with pytest.raises(ValueError, match="requires fp16 or fp32"):
        build(request, None)


@pytest.mark.parametrize("edge", [1334, 800.0, None])
def test_processor_long_edge_fits_the_native_profile(tmp_path, edge):
    _write_config(tmp_path)
    path = tmp_path / "preprocessor_config.json"
    processor = json.loads(path.read_text())
    processor["size"]["longest_edge"] = edge
    path.write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError, match="longest_edge"):
        read_config(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [("image_mean", 1e100), ("image_std", 1e-50), ("image_std", 1e-40)],
)
def test_preprocessor_normalization_must_be_finite_in_float32(tmp_path, key, value):
    _write_config(tmp_path)
    path = tmp_path / "preprocessor_config.json"
    processor = json.loads(path.read_text())
    processor[key][0] = value
    path.write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError, match="normalization|image_mean|image_std"):
        read_config(tmp_path)


def test_omitted_num_channels_uses_reference_rgb_default(tmp_path):
    _write_config(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    config.pop("num_channels")
    path.write_text(json.dumps(config), encoding="utf-8")
    assert read_config(tmp_path).num_queries == 300


@pytest.mark.parametrize(
    ("filename", "first", "second"),
    [
        ("config.json", '"0": "bag"', '"0": "coat", "0": "bag"'),
        (
            "preprocessor_config.json",
            '"longest_edge": 1333',
            '"longest_edge": 1600, "longest_edge": 1333',
        ),
    ],
)
def test_checkpoint_rejects_duplicate_metadata_keys(tmp_path, filename, first, second):
    _write_config(tmp_path)
    path = tmp_path / filename
    path.write_text(path.read_text().replace(first, second), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_config(tmp_path)


@pytest.mark.parametrize("width", [640, 800])
def test_build_rejects_profile_smaller_than_every_resized_image(tmp_path, width):
    from tensorrt_model_connect import BuildRequest

    from families.conditional_detr.model import build

    _write_config(tmp_path)
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "test.bundle",
        family="conditional_detr",
        task="image_to_boxes",
        precision="fp32",
        image_height=640,
        image_width=width,
    )
    with pytest.raises(ValueError, match="cannot fit a resized image"):
        build(request, None)


def test_omitted_fields_use_pinned_reference_defaults(tmp_path):
    _write_config(tmp_path)
    expected = read_config(tmp_path)
    model_path = tmp_path / "config.json"
    config = json.loads(model_path.read_text())
    for name in (
        "num_queries",
        "d_model",
        "encoder_layers",
        "decoder_layers",
        "encoder_attention_heads",
        "decoder_attention_heads",
        "encoder_ffn_dim",
        "decoder_ffn_dim",
    ):
        config.pop(name)
    model_path.write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert read_config(tmp_path) == expected


@pytest.mark.parametrize("name", ["do_resize", "size", "resample", "rescale_factor", "image_mean"])
def test_explicit_null_is_not_a_processor_default(tmp_path, name):
    _write_config(tmp_path)
    path = tmp_path / "preprocessor_config.json"
    processor = json.loads(path.read_text())
    processor[name] = None
    path.write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError):
        read_config(tmp_path)


@pytest.mark.parametrize("width", [889, 1332])
def test_profile_accepts_an_unchanged_capped_image(tmp_path, width):
    from families.conditional_detr.model import _image_profile

    _write_config(tmp_path)
    assert _image_profile(read_config(tmp_path), 640, width) == (640, width)
