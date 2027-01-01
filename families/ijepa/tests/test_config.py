# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for I-JEPA config, preprocessor, checkpoint, and build-option validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.ijepa.checkpoint import load_weights, read_metadata, weight_shapes
from families.ijepa.model import build
from tensorrt_model_connect.build import BuildRequest


def _tiny_config() -> dict:
    return {
        "model_type": "ijepa",
        "architectures": ["IJepaModel"],
        "num_channels": 3,
        "hidden_size": 16,
        "intermediate_size": 64,
        "mlp_ratio": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "image_size": 16,
        "patch_size": 8,
        "hidden_act": "gelu",
        "qkv_bias": True,
        "layer_norm_eps": 1e-6,
    }


def _tiny_processor() -> dict:
    return {
        "image_processor_type": "ViTImageProcessor",
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "resample": 2,
        "rescale_factor": 0.00392156862745098,
        "size": {"height": 16, "width": 16},
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }


def _write_checkpoint(root: Path, cfg_override=None, proc_override=None, *, write_weights=True):
    cfg = _tiny_config()
    if cfg_override:
        cfg.update(cfg_override)
    proc = _tiny_processor()
    if proc_override:
        proc.update(proc_override)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    if write_weights:
        meta = read_metadata(root)
        tensors = {
            name: np.zeros(shape, dtype=np.float32) for name, shape in weight_shapes(meta).items()
        }
        save_file(tensors, str(root / "model.safetensors"))


def test_valid_tiny_checkpoint_parses_and_loads(tmp_path: Path):
    _write_checkpoint(tmp_path)
    meta = read_metadata(tmp_path)
    assert meta["grid_rows"] == 2 and meta["grid_cols"] == 2 and meta["num_patches"] == 4
    assert meta["head_dim"] == 4
    weights = load_weights(tmp_path, meta)
    assert len(weights) == len(weight_shapes(meta))


def test_duplicate_json_keys_rejected(tmp_path: Path):
    _write_checkpoint(tmp_path, write_weights=False)
    (tmp_path / "config.json").write_text(
        '{"model_type": "ijepa", "model_type": "ijepa"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        read_metadata(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", True),
        ("hidden_size", 16.0),
        ("hidden_size", None),
        ("qkv_bias", 1),
        ("qkv_bias", None),
        ("hidden_act", "gelu_pytorch_tanh"),
        ("add_pooling_layer", True),
        ("use_mask_token", True),
        ("layer_norm_eps", 0.0),
        ("layer_norm_eps", float("nan")),
        ("mlp_ratio", 3),
        ("num_attention_heads", 3),
        ("patch_size", 5),
        ("architectures", ["IJepaForImageClassification"]),
    ],
)
def test_invalid_config_fields_rejected(tmp_path: Path, field, value):
    _write_checkpoint(tmp_path, write_weights=False)
    cfg = _tiny_config()
    cfg[field] = value
    text = json.dumps(cfg, allow_nan=True)
    (tmp_path / "config.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_metadata(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_processor_type", "ConvNextImageProcessor"),
        ("resample", 3),
        ("do_center_crop", True),
        ("do_resize", False),
        ("size", {"shortest_edge": 16}),
        ("size", {"height": 32, "width": 16}),
        ("image_std", [0.5, 0.0, 0.5]),
        ("image_mean", [0.5, -0.1, 0.5]),
        ("rescale_factor", 0.5),
    ],
)
def test_invalid_processor_fields_rejected(tmp_path: Path, field, value):
    _write_checkpoint(tmp_path, proc_override={field: value}, write_weights=False)
    with pytest.raises(ValueError):
        read_metadata(tmp_path)


def test_checkpoint_rejects_wrong_dtype_extra_tensor_and_nonfinite(tmp_path: Path):
    _write_checkpoint(tmp_path)
    meta = read_metadata(tmp_path)
    shapes = weight_shapes(meta)

    bad_dtype = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    bad_dtype["layernorm.weight"] = np.zeros((meta["hidden_size"],), dtype=np.float16)
    save_file(bad_dtype, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="Invalid I-JEPA tensor"):
        load_weights(tmp_path, meta)

    extra = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    extra["embeddings.cls_token"] = np.zeros((1, 1, meta["hidden_size"]), dtype=np.float32)
    save_file(extra, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="do not match config"):
        load_weights(tmp_path, meta)

    nonfinite = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    nonfinite["layernorm.bias"][0] = np.nan
    save_file(nonfinite, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load_weights(tmp_path, meta)


def test_build_rejects_unsupported_options(tmp_path: Path):
    _write_checkpoint(tmp_path)
    base = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="ijepa",
        task="image_to_token_and_pooled_features",
        precision="fp32",
    )
    for overrides in (
        {"precision": "bf16"},
        {"precision": "fp16", "quantization": "nvfp4"},
        {"task": "image_to_class_scores"},
        {"backend": "trt_rtx"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "fp8"},
        {"fp32_layers": (0,)},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 256},
        {"video_num_frames": 8},
        {"image_height": 384},
        {"image_width": 384},
    ):
        req = BuildRequest(**(base | overrides))
        with pytest.raises((ValueError, NotImplementedError)):
            build(req, None)  # type: ignore[arg-type]
