# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight header, shape, dtype, finiteness, and attn_mask_probs checks for EoMT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.eomt.config import EomtConfig
from families.eomt.weights import expected_tensors, load


def _tiny_config() -> EomtConfig:
    return EomtConfig(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        mlp_ratio=4.0,
        layer_norm_eps=1e-6,
        num_queries=6,
        num_register_tokens=2,
        num_blocks=2,
        num_upscale_blocks=2,
        shortest_edge=32,
        longest_edge=32,
        rescale_factor=1.0 / 255.0,
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        labels=("person", "car", "road"),
    )


def _valid_tensors(config: EomtConfig) -> dict[str, np.ndarray]:
    tensors = {
        name: np.zeros(shape, dtype=np.float32)
        for name, (shape, _) in expected_tensors(config).items()
    }
    tensors["attn_mask_probs"] = np.array([0.0, 1.0], dtype=np.float32)
    return tensors


def test_load_valid_checkpoint_allows_training_only_criterion_buffer(tmp_path: Path) -> None:
    config = _tiny_config()
    tensors = _valid_tensors(config)
    tensors["criterion.empty_weight"] = np.ones((config.num_labels + 1,), dtype=np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    loaded = load(tmp_path, config)
    assert set(loaded) == set(expected_tensors(config))
    assert "criterion.empty_weight" not in loaded


def test_missing_or_unexpected_tensor_rejected(tmp_path: Path) -> None:
    config = _tiny_config()
    with pytest.raises(FileNotFoundError):
        load(tmp_path, config)

    missing = _valid_tensors(config)
    del missing["query.weight"]
    save_file(missing, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="missing"):
        load(tmp_path, config)

    extra = _valid_tensors(config)
    extra["unexpected.weight"] = np.zeros((4,), dtype=np.float32)
    save_file(extra, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="unexpected"):
        load(tmp_path, config)


def test_wrong_shape_dtype_or_nonfinite_rejected(tmp_path: Path) -> None:
    config = _tiny_config()

    bad_shape = _valid_tensors(config)
    bad_shape["class_predictor.bias"] = np.zeros((config.num_labels,), dtype=np.float32)
    save_file(bad_shape, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="class_predictor.bias"):
        load(tmp_path, config)

    bad_dtype = _valid_tensors(config)
    bad_dtype["query.weight"] = bad_dtype["query.weight"].astype(np.float16)
    save_file(bad_dtype, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="query.weight"):
        load(tmp_path, config)

    nonfinite = _valid_tensors(config)
    nonfinite["layernorm.bias"][0] = np.nan
    save_file(nonfinite, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load(tmp_path, config)


def test_stochastic_attn_mask_prob_rejected(tmp_path: Path) -> None:
    config = _tiny_config()
    tensors = _valid_tensors(config)
    tensors["attn_mask_probs"] = np.array([0.0, 0.5], dtype=np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="stochastic attn_mask_probs"):
        load(tmp_path, config)
