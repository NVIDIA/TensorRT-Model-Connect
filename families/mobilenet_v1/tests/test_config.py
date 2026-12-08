# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import numpy as np
import pytest

from families.mobilenet_v1.checkpoint import (
    _preflight_bin_size,
    _require_safe_torch_version,
    compute_conv_specs,
    expected_weight_shapes,
    fold_batch_norm,
    load_folded_weights,
    read_config,
)
from families.mobilenet_v1.graph import compute_padding
from families.mobilenet_v1.model import build
from tensorrt_model_connect.build import BuildRequest


@pytest.fixture
def metadata(tmp_path):
    config = {
        "model_type": "mobilenet_v1",
        "architectures": ["MobileNetV1ForImageClassification"],
        "num_channels": 3,
        "image_size": 192,
        "depth_multiplier": 0.75,
        "min_depth": 8,
        "hidden_act": "relu6",
        "tf_padding": True,
        "layer_norm_eps": 0.001,
        "id2label": {str(i): f"class {i}" for i in range(1001)},
    }
    processor = {
        "image_processor_type": "MobileNetV1ImageProcessor",
        "do_resize": True,
        "size": {"shortest_edge": 224},
        "resample": 2,
        "do_center_crop": True,
        "crop_size": {"height": 192, "width": 192},
        "do_rescale": True,
        "rescale_factor": 1 / 255,
        "do_normalize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    return tmp_path, config, processor


def write_metadata(path, config, processor):
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")


def test_checkpoint_layout_and_shapes(metadata):
    path, config, processor = metadata
    write_metadata(path, config, processor)
    cfg = read_config(path)
    assert cfg.num_classes == 1001
    assert cfg.input_image_h == 192
    assert cfg.input_image_w == 192
    assert cfg.resize_shortest_edge == 224
    assert cfg.labels[0] == "class 0"
    assert cfg.labels[1000] == "class 1000"

    specs = compute_conv_specs(cfg)
    assert len(specs) == 27
    assert specs[0].out_channels == 24
    assert specs[-1].out_channels == 768

    shapes = expected_weight_shapes(cfg)
    assert len(shapes) == 27 * 5 + 2
    assert shapes["mobilenet_v1.conv_stem.convolution.weight"] == (24, 3, 3, 3)
    assert shapes["mobilenet_v1.layer.0.convolution.weight"] == (24, 1, 3, 3)
    assert shapes["mobilenet_v1.layer.1.convolution.weight"] == (48, 24, 1, 1)
    assert shapes["mobilenet_v1.layer.25.convolution.weight"] == (768, 768, 1, 1)
    assert shapes["classifier.weight"] == (1001, 768)
    assert shapes["classifier.bias"] == (1001,)


def test_omitted_fields_use_pinned_transformers_defaults(tmp_path):
    minimal_config = {
        "model_type": "mobilenet_v1",
        "architectures": ["MobileNetV1ForImageClassification"],
        "id2label": {"0": "background", "1": "object"},
    }
    write_metadata(tmp_path, minimal_config, {})
    cfg = read_config(tmp_path)
    assert cfg.num_channels == 3
    assert cfg.image_size == 224
    assert cfg.depth_multiplier == 1.0
    assert cfg.min_depth == 8
    assert cfg.hidden_act == "relu6"
    assert cfg.tf_padding is True
    assert cfg.layer_norm_eps == 0.001
    assert cfg.do_resize is True
    assert cfg.resize_shortest_edge == 256
    assert cfg.do_center_crop is True
    assert cfg.crop_height == 224
    assert cfg.crop_width == 224
    assert cfg.do_rescale is True
    assert cfg.do_normalize is True
    assert cfg.image_mean == (0.5, 0.5, 0.5)
    assert cfg.image_std == (0.5, 0.5, 0.5)


def test_duplicate_json_keys_rejected(metadata):
    path, _, processor = metadata
    (path / "config.json").write_text(
        '{"model_type":"mobilenet_v1","model_type":"mobilenet_v1"}', encoding="utf-8"
    )
    (path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        read_config(path)


@pytest.mark.parametrize(
    ("source", "key", "value"),
    [
        ("config", "num_channels", 4),
        ("config", "num_channels", True),
        ("config", "image_size", 192.0),
        ("config", "depth_multiplier", 0.0),
        ("config", "depth_multiplier", True),
        ("config", "depth_multiplier", None),
        ("config", "depth_multiplier", 10**400),
        ("config", "min_depth", 0),
        ("config", "hidden_act", "gelu"),
        ("config", "hidden_act", None),
        ("config", "tf_padding", 1),
        ("config", "layer_norm_eps", 0.0),
        ("config", "id2label", {"00": "wrong"}),
        ("config", "id2label", {"0": ""}),
        ("config", "num_labels", 1000),
        ("config", "_name_or_path", None),
        ("config", "_name_or_path", 123),
        ("processor", "image_processor_type", "ConvNextImageProcessor"),
        ("processor", "do_resize", 1),
        ("processor", "resample", 3),
        ("processor", "size", {"shortest_edge": 224, "height": 224}),
        ("processor", "crop_size", {"height": 192.5, "width": 192}),
        ("processor", "do_center_crop", False),
        ("processor", "do_normalize", None),
        ("processor", "rescale_factor", 1e-46),
        ("processor", "image_std", [1e-50, 0.5, 0.5]),
        ("processor", "image_mean", [float("nan"), 0.5, 0.5]),
        ("processor", "unknown_option", True),
    ],
)
def test_invalid_metadata_rejected(metadata, source, key, value):
    path, config, processor = metadata
    config, processor = copy.deepcopy((config, processor))
    (config if source == "config" else processor)[key] = value
    write_metadata(path, config, processor)
    with pytest.raises(ValueError):
        read_config(path)


def test_boundary_image_std_1e_6_is_accepted(metadata):
    path, config, processor = metadata
    processor = copy.deepcopy(processor)
    processor["image_std"] = [1e-6, 1e-6, 1e-6]
    write_metadata(path, config, processor)
    cfg = read_config(path)
    assert cfg.image_std == (1e-6, 1e-6, 1e-6)


def test_padding_matches_tensorflow_and_symmetric_rules():
    assert compute_padding(192, 192, 3, 2, tf_padding=True) == ((0, 0), (1, 1))
    assert compute_padding(96, 96, 3, 1, tf_padding=True) == ((1, 1), (1, 1))
    assert compute_padding(96, 96, 1, 1, tf_padding=True) == ((0, 0), (0, 0))
    assert compute_padding(75, 75, 3, 2, tf_padding=True) == ((1, 1), (1, 1))
    assert compute_padding(192, 192, 3, 2, tf_padding=False) == ((1, 1), (1, 1))


def test_fold_batch_norm_uses_float64_for_tiny_variance():
    # Exact binary-representable float32 inputs where float32 folding loses
    # precision in (beta - running_mean * scale) due to catastrophic cancellation,
    # while float64 folding preserves the true float32-rounded result.
    conv_w = np.array([[[[1.0, -0.5], [0.25, 2.0]]]], dtype=np.float32)
    gamma = np.array([1.0], dtype=np.float32)
    beta = np.array([1024.0], dtype=np.float32)
    mean = np.array([1024.0], dtype=np.float32)
    var = np.array([1.0], dtype=np.float32)
    eps = 1e-6

    fw, fb = fold_batch_norm(conv_w, gamma, beta, mean, var, eps, prefix="test")
    expected_scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + np.float64(eps))
    expected_w = (conv_w.astype(np.float64) * expected_scale[:, None, None, None]).astype(
        np.float32
    )
    expected_b = (beta.astype(np.float64) - mean.astype(np.float64) * expected_scale).astype(
        np.float32
    )
    naive_f32_scale = gamma / np.sqrt(var + np.float32(eps))
    naive_f32_b = beta - mean * naive_f32_scale
    assert not np.array_equal(naive_f32_b, expected_b)
    np.testing.assert_array_equal(fw, expected_w)
    np.testing.assert_array_equal(fb, expected_b)

    with pytest.raises(ValueError, match="Negative BatchNorm running_var"):
        fold_batch_norm(
            conv_w, gamma, beta, mean, np.array([-1e-4], dtype=np.float32), eps, prefix="test"
        )


def test_safetensors_weight_validation(metadata):
    safetensors = pytest.importorskip("safetensors.numpy")
    path, config, processor = metadata
    config["depth_multiplier"] = 0.25
    config["min_depth"] = 8
    config["id2label"] = {"0": "a", "1": "b"}
    write_metadata(path, config, processor)
    cfg = read_config(path)

    shapes = expected_weight_shapes(cfg)
    tensors = {
        name: (
            np.ones(shape, dtype=np.float32)
            if name.endswith(".running_var")
            else np.zeros(shape, dtype=np.float32)
        )
        for name, shape in shapes.items()
    }
    safetensors.save_file(tensors, str(path / "model.safetensors"))
    folded = load_folded_weights(path, cfg)
    assert len(folded) == 28

    bad = dict(tensors)
    bad["mobilenet_v1.conv_stem.normalization.running_var"] = np.full((8,), -0.1, dtype=np.float32)
    safetensors.save_file(bad, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="Negative BatchNorm running_var"):
        load_folded_weights(path, cfg)

    extra = dict(tensors)
    extra["unexpected.weight"] = np.zeros((1,), dtype=np.float32)
    safetensors.save_file(extra, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="tensor names mismatch"):
        load_folded_weights(path, cfg)

    wrong_shape = dict(tensors)
    wrong_shape["classifier.bias"] = np.zeros((3,), dtype=np.float32)
    safetensors.save_file(wrong_shape, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="tensor shape or dtype"):
        load_folded_weights(path, cfg)

    wrong_dtype = dict(tensors)
    wrong_dtype["classifier.bias"] = np.zeros((2,), dtype=np.float16)
    safetensors.save_file(wrong_dtype, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="tensor shape or dtype"):
        load_folded_weights(path, cfg)


def test_bin_loader_rejects_unpatched_torch_versions():
    _require_safe_torch_version("2.10.0")
    _require_safe_torch_version("2.10.0.post1")
    _require_safe_torch_version("2.12.0+cu130")
    _require_safe_torch_version("2.15.0a0+875d815")
    for old in (
        "2.10.0rc1",
        "2.10.0a0",
        "2.10.0.dev20260101",
        "2.9.1",
        "2.6.0",
        "2.5.1",
        "2.0.0+cu118",
        "1.13.1",
        "unknown",
    ):
        with pytest.raises(RuntimeError):
            _require_safe_torch_version(old)


def test_bin_loader_rejects_oversized_bin(metadata):
    path, config, processor = metadata
    config["depth_multiplier"] = 0.25
    config["min_depth"] = 8
    config["id2label"] = {"0": "a", "1": "b"}
    write_metadata(path, config, processor)
    cfg = read_config(path)
    oversized = path / "pytorch_model.bin"
    with oversized.open("wb") as handle:
        handle.truncate(16 * 1024 * 1024)
    with pytest.raises(ValueError, match="exceeds expected bound"):
        _preflight_bin_size(oversized, expected_weight_shapes(cfg))


def test_unsupported_build_requests_rejected(metadata):
    path, config, processor = metadata
    write_metadata(path, config, processor)

    class _DummyWriter:
        pass

    with pytest.raises(NotImplementedError):
        build(
            BuildRequest(
                model_dir=path,
                output_path=path / "out.bundle",
                family="mobilenet_v1",
                task="image_to_class_scores",
                precision="fp32",
                dynamic_kv_cache=True,
            ),
            _DummyWriter(),
        )

    for kwargs in (
        {"precision": "fp16"},
        {"task": "text_continuation"},
        {"backend": "trt_rtx"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "fp8"},
        {"fp32_layers": (0,)},
        {"image_height": 224},
        {"image_width": 224},
        {"max_sequence_length": 16},
        {"video_num_frames": 4},
        {"mtp_seq_len": 2},
    ):
        base = {
            "model_dir": path,
            "output_path": path / "out.bundle",
            "family": "mobilenet_v1",
            "task": "image_to_class_scores",
            "precision": "fp32",
        }
        base.update(kwargs)
        with pytest.raises(ValueError):
            build(BuildRequest(**base), _DummyWriter())
