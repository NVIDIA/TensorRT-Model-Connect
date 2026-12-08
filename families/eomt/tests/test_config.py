# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration validation and build-request policy tests for EoMT (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.eomt import config as eomt_config
from families.eomt import model as eomt_model
from families.eomt import weights as eomt_weights


def _base_config() -> dict:
    return {
        "model_type": "eomt",
        "architectures": ["EomtForUniversalSegmentation"],
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "hidden_act": "gelu",
        "image_size": 32,
        "patch_size": 8,
        "num_channels": 3,
        "mlp_ratio": 4,
        "layer_norm_eps": 1e-6,
        "num_queries": 8,
        "num_register_tokens": 2,
        "num_blocks": 2,
        "num_upscale_blocks": 2,
        "use_swiglu_ffn": False,
        "id2label": {"0": "person", "1": "car", "2": "road"},
    }


def _base_processor() -> dict:
    return {
        "data_format": "channels_first",
        "default_to_square": False,
        "do_center_crop": None,
        "crop_size": None,
        "do_normalize": True,
        "do_pad": True,
        "do_rescale": True,
        "do_resize": True,
        "do_split_image": False,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "resample": 2,
        "rescale_factor": 1.0 / 255.0,
        "size": {"shortest_edge": 32, "longest_edge": 32},
    }


def _write_dir(tmp_path: Path, cfg: dict | None = None, proc: dict | None = None) -> Path:
    if cfg is not None:
        (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if proc is not None:
        (tmp_path / "preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    return tmp_path


def test_load_valid_config(tmp_path: Path) -> None:
    model_dir = _write_dir(tmp_path, _base_config(), _base_processor())
    loaded = eomt_config.load(model_dir)
    assert loaded.image_size == 32
    assert loaded.patch_size == 8
    assert loaded.grid_size == 4
    assert loaded.num_patches == 16
    assert loaded.num_prefix_tokens == 3
    assert loaded.mask_size == 16
    assert loaded.mlp_hidden_size == 256
    assert loaded.labels == ("person", "car", "road")
    assert loaded.num_labels == 3


def _dinov3_config() -> dict:
    values = _base_config()
    del values["mlp_ratio"]
    del values["use_swiglu_ffn"]
    return {
        **values,
        "model_type": "eomt_dinov3",
        "architectures": ["EomtDinov3ForUniversalSegmentation"],
        "intermediate_size": 96,
        "rope_parameters": {"rope_theta": 100.0},
    }


def test_dinov3_config_uses_the_checkpoint_mlp_width_and_rope(tmp_path: Path) -> None:
    config = eomt_config.load(_write_dir(tmp_path, _dinov3_config(), _base_processor()))
    assert config.mlp_hidden_size == 96
    assert config.rope_theta == 100.0


def test_dinov3_missing_mlp_width_matches_transformers_default(tmp_path: Path) -> None:
    values = _dinov3_config()
    del values["intermediate_size"]
    config = eomt_config.load(_write_dir(tmp_path, values, _base_processor()))
    assert config.mlp_hidden_size == 4096


def test_dinov3_uses_native_projection_keys_without_key_bias(tmp_path: Path) -> None:
    config = eomt_config.load(_write_dir(tmp_path, _dinov3_config(), _base_processor()))
    tensors = eomt_weights.expected_tensors(config)
    assert tensors["embeddings.patch_embeddings.weight"] == ((64, 3, 8, 8), "F32")
    assert "embeddings.position_embeddings.weight" not in tensors
    assert "layers.0.attention.k_proj.bias" not in tensors
    assert tensors["layers.0.attention.o_proj.bias"] == ((64,), "F32")
    assert tensors["layers.0.mlp.up_proj.weight"] == ((96, 64), "F32")
    assert tensors["layers.0.mlp.down_proj.weight"] == ((64, 96), "F32")


@pytest.mark.parametrize("image_size", [32, 40])
def test_dinov3_rope_uses_patch_centers_and_excludes_prefix(
    tmp_path: Path, image_size: int
) -> None:
    from families.eomt.rope import rotary_tables

    values = {**_dinov3_config(), "image_size": image_size}
    processor = {
        **_base_processor(),
        "size": {"shortest_edge": image_size, "longest_edge": image_size},
    }
    config = eomt_config.load(_write_dir(tmp_path, values, processor))
    prefix = config.num_prefix_tokens + config.num_queries
    cos, sin = rotary_tables(config, prefix)
    assert cos.dtype == sin.dtype == np.float32
    assert cos.shape == sin.shape == (1, 1, prefix + config.num_patches, 16)
    np.testing.assert_array_equal(cos[0, 0, :prefix], 1.0)
    np.testing.assert_array_equal(sin[0, 0, :prefix], 0.0)
    last = config.grid_size - 1
    inverse_frequency = np.array([1.0, 0.316227766, 0.1, 0.031622777], dtype=np.float32)
    for row, col in ((0, 2), (last, last)):
        center = (np.array([row, col], dtype=np.float32) + 0.5) / config.grid_size
        scaled_center = np.float32(2 * np.pi) * (2 * center - 1)
        angles = np.outer(scaled_center, inverse_frequency).reshape(-1)
        expected = np.tile(angles, 2)
        token = prefix + row * config.grid_size + col
        np.testing.assert_allclose(cos[0, 0, token], np.cos(expected), atol=3e-7, rtol=0)
        np.testing.assert_allclose(sin[0, 0, token], np.sin(expected), atol=3e-7, rtol=0)


@pytest.mark.parametrize(
    "patch,message",
    [
        ({"use_gated_mlp": True}, "use_gated_mlp"),
        ({"key_bias": True}, "key_bias"),
        ({"num_attention_heads": 32}, "RoPE head width"),
        ({"rope_parameters": {"rope_type": "linear"}}, "rope_type"),
        ({"rope_parameters": {"rope_theta": 0.0}}, "rope_theta"),
    ],
)
def test_dinov3_rejects_unsupported_topology(tmp_path: Path, patch: dict, message: str) -> None:
    model_dir = _write_dir(tmp_path, {**_dinov3_config(), **patch}, _base_processor())
    with pytest.raises((NotImplementedError, ValueError), match=message):
        eomt_config.load(model_dir)


def test_missing_and_duplicate_json_keys_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="config.json"):
        eomt_config.load(tmp_path)

    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="preprocessor_config.json"):
        eomt_config.load(tmp_path)

    (tmp_path / "preprocessor_config.json").write_text(
        '{"do_resize": true, "do_resize": false}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeats the key"):
        eomt_config.load(tmp_path)


@pytest.mark.parametrize(
    "patch,exc",
    [
        ({"model_type": "eomt_dinov3"}, NotImplementedError),
        ({"architectures": ["OtherModel"]}, NotImplementedError),
        ({"num_channels": 4}, NotImplementedError),
        ({"use_swiglu_ffn": True}, NotImplementedError),
        ({"use_swiglu_ffn": "false"}, ValueError),
        ({"hidden_act": "relu"}, NotImplementedError),
        ({"image_size": 30}, NotImplementedError),
        ({"hidden_size": 65}, NotImplementedError),
        ({"hidden_size": True}, ValueError),
        ({"hidden_size": 64.0}, ValueError),
        ({"mlp_ratio": 0}, ValueError),
        ({"mlp_ratio": 1.3333}, NotImplementedError),
        ({"layer_norm_eps": 0.0}, ValueError),
        ({"layer_norm_eps": 1e-60}, ValueError),
        ({"num_blocks": 0}, ValueError),
        ({"num_blocks": 5}, NotImplementedError),
        ({"num_register_tokens": -1}, ValueError),
        ({"num_upscale_blocks": 7}, NotImplementedError),
        ({"id2label": {}}, ValueError),
        ({"id2label": {"00": "person", "1": "car"}}, ValueError),
        ({"id2label": {"+0": "person"}}, ValueError),
        ({"id2label": {" 0": "person"}}, ValueError),
        ({"id2label": {"0": "person", "2": "road"}}, ValueError),
        ({"id2label": {"0": ""}}, ValueError),
    ],
)
def test_invalid_model_config_rejected(tmp_path: Path, patch: dict, exc: type[Exception]) -> None:
    cfg = {**_base_config(), **patch}
    _write_dir(tmp_path, cfg, _base_processor())
    with pytest.raises(exc):
        eomt_config.load(tmp_path)


@pytest.mark.parametrize(
    "patch,exc",
    [
        ({"do_resize": False}, NotImplementedError),
        ({"do_rescale": False}, NotImplementedError),
        ({"do_normalize": False}, NotImplementedError),
        ({"do_pad": False}, NotImplementedError),
        ({"do_split_image": True}, NotImplementedError),
        ({"do_center_crop": True}, NotImplementedError),
        ({"crop_size": {"height": 32, "width": 32}}, NotImplementedError),
        ({"default_to_square": True}, NotImplementedError),
        ({"data_format": "channels_last"}, NotImplementedError),
        ({"resample": 3}, NotImplementedError),
        ({"size": {"height": 32, "width": 32}}, NotImplementedError),
        ({"size": {"shortest_edge": 32}}, NotImplementedError),
        ({"size": {"shortest_edge": 32, "longest_edge": None}}, ValueError),
        ({"size": {"shortest_edge": 64, "longest_edge": 64}}, NotImplementedError),
        ({"size": {"shortest_edge": 32, "longest_edge": 64}}, NotImplementedError),
        ({"rescale_factor": 0.0}, ValueError),
        ({"rescale_factor": 1e-45}, ValueError),
        ({"image_mean": [0.5, 0.5]}, ValueError),
        ({"image_mean": [1e40, 0.5, 0.5]}, ValueError),
        ({"image_std": [0.0, 0.5, 0.5]}, ValueError),
        ({"image_std": [1e-40, 0.5, 0.5]}, ValueError),
    ],
)
def test_invalid_processor_config_rejected(
    tmp_path: Path, patch: dict, exc: type[Exception]
) -> None:
    proc = {**_base_processor(), **patch}
    _write_dir(tmp_path, _base_config(), proc)
    with pytest.raises(exc):
        eomt_config.load(tmp_path)


def _request(model_dir: Path, **overrides):
    defaults = {
        "model_dir": model_dir,
        "task": "image_to_semantic_segmentation",
        "backend": "trt",
        "precision": "fp32",
        "quantization": None,
        "fp32_layers": (),
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "dynamic_kv_cache": False,
        "video_num_frames": None,
        "max_sequence_length": None,
        "mtp_seq_len": None,
        "max_prefill_tokens": None,
        "image_height": None,
        "image_width": None,
        "verbose": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    "overrides,exc",
    [
        ({"task": "image_to_boxes"}, ValueError),
        ({"backend": "rtx"}, ValueError),
        ({"precision": "fp16"}, ValueError),
        ({"precision": "bf16"}, ValueError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"fp32_layers": ("layer0",)}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"video_num_frames": 4}, NotImplementedError),
        ({"max_sequence_length": 16}, NotImplementedError),
        ({"mtp_seq_len": 2}, NotImplementedError),
        ({"image_height": 64}, NotImplementedError),
        ({"image_width": 64}, NotImplementedError),
    ],
)
def test_build_request_policy_rejects_unsupported_options(
    tmp_path: Path, overrides: dict, exc: type[Exception]
) -> None:
    _write_dir(tmp_path, _base_config(), _base_processor())
    with pytest.raises(exc):
        eomt_model.build(_request(tmp_path, **overrides), writer=None)
