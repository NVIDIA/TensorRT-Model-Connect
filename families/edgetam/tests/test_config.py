# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for strict EdgeTAM checkpoint configuration validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.edgetam.config import load_config


def _write_valid_checkpoint(root: Path) -> None:
    config = {
        "model_type": "edgetam",
        "architectures": ["EdgeTamModel"],
        "image_size": 1024,
        "prompt_encoder_config": {
            "image_size": 1024,
            "patch_size": 16,
            "hidden_size": 256,
            "num_point_embeddings": 4,
            "layer_norm_eps": 1e-6,
        },
        "mask_decoder_config": {
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "attention_downsample_rate": 2,
            "mlp_dim": 2048,
            "num_multimask_outputs": 3,
            "iou_head_depth": 3,
            "iou_head_hidden_dim": 256,
            "hidden_act": "gelu",
        },
        "vision_config": {
            "fpn_hidden_size": 256,
            "num_feature_levels": 3,
            "backbone_feature_sizes": [[256, 256], [128, 128], [64, 64]],
        },
    }
    pre = {
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
        "do_pad": None,
        "do_center_crop": None,
        "resample": 2,
        "size": {"height": 1024, "width": 1024},
        "mask_size": {"height": 256, "width": 256},
        "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    proc = {"target_size": 1024, "point_pad_value": -10}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    (root / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")


def test_load_config_accepts_valid_checkpoint(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    cfg = load_config(tmp_path)
    assert cfg.image_size == 1024
    assert cfg.embedding_grid_size == 64
    assert cfg.low_res_mask_size == 256
    assert cfg.num_multimask_outputs == 3
    meta = cfg.runtime_metadata()
    assert meta["image_size"] == 1024
    assert meta["point_pad_value"] == -10


def test_load_config_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    (tmp_path / "processor_config.json").write_text(
        '{"target_size": 1024, "target_size": 1024, "point_pad_value": -10}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats the key"):
        load_config(tmp_path)


def test_load_config_rejects_bool_or_float_for_integer(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    data["image_size"] = 1024.0
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="positive int32"):
        load_config(tmp_path)

    data["image_size"] = True
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="positive int32"):
        load_config(tmp_path)


def test_load_config_rejects_non_finite_and_zero_std(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    pre = json.loads((tmp_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    pre["image_std"] = [0.0, 0.224, 0.225]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    with pytest.raises(ValueError, match="positive float32"):
        load_config(tmp_path)

    pre["image_std"] = [0.229, 0.224, 0.225]
    pre["rescale_factor"] = 1e-45
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    with pytest.raises(ValueError, match="reciprocal"):
        load_config(tmp_path)


def test_load_config_rejects_unsupported_topology(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    data["mask_decoder_config"]["num_hidden_layers"] = 3
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="num_hidden_layers"):
        load_config(tmp_path)


def test_load_config_accepts_architecture_without_model_type(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    del data["model_type"]
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    cfg = load_config(tmp_path)
    assert cfg.image_size == 1024

    del data["architectures"]
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="model_type='edgetam' or architectures"):
        load_config(tmp_path)

    # Explicit null for model_type or architectures must be rejected, not treated as absent.
    _write_valid_checkpoint(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    data["model_type"] = None
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="config.model_type must be a string"):
        load_config(tmp_path)

    _write_valid_checkpoint(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    data["architectures"] = None
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="config.architectures must be a list"):
        load_config(tmp_path)


def test_load_config_rejects_numeric_zero_for_optional_false_booleans(tmp_path: Path) -> None:
    _write_valid_checkpoint(tmp_path)
    pre = json.loads((tmp_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    pre["do_pad"] = 0
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="do_pad"):
        load_config(tmp_path)

    pre["do_pad"] = False
    pre["do_center_crop"] = 0.0
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="do_center_crop"):
        load_config(tmp_path)
