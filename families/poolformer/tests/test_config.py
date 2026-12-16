# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint configuration and preprocessing validation for PoolFormer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.poolformer import config


def _write_checkpoint_meta(
    directory: Path,
    *,
    model_updates: dict | None = None,
    processor_updates: dict | None = None,
) -> Path:
    model_meta = {
        "model_type": "poolformer",
        "architectures": ["PoolFormerForImageClassification"],
        "num_channels": 3,
        "num_encoder_blocks": 4,
        "num_hidden_layers": 12,
        "depths": [2, 2, 6, 2],
        "hidden_sizes": [64, 128, 320, 512],
        "patch_sizes": [7, 3, 3, 3],
        "strides": [4, 2, 2, 2],
        "padding": [2, 1, 1, 1],
        "pool_size": 3,
        "mlp_ratio": 4.0,
        "hidden_act": "gelu",
        "use_layer_scale": True,
        "id2label": {"0": "tench", "1": "goldfish"},
    }
    if model_updates:
        model_meta.update(model_updates)
    proc_meta = {
        "crop_pct": 0.9,
        "do_normalize": True,
        "do_resize_and_center_crop": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "resample": 3,
        "size": 224,
    }
    if processor_updates:
        proc_meta.update(processor_updates)
    (directory / "config.json").write_text(json.dumps(model_meta), encoding="utf-8")
    (directory / "preprocessor_config.json").write_text(json.dumps(proc_meta), encoding="utf-8")
    return directory


def test_resolve_valid_poolformer_s12_layout(tmp_path: Path) -> None:
    resolved = config.resolve(_write_checkpoint_meta(tmp_path))
    assert resolved.image_size == 224
    assert resolved.resize_shortest_edge == 248
    assert resolved.depths == (2, 2, 6, 2)
    assert resolved.hidden_sizes == (64, 128, 320, 512)
    assert resolved.intermediate_size(0) == 256
    assert resolved.intermediate_size(3) == 2048
    assert resolved.labels == ["tench", "goldfish"]


@pytest.mark.parametrize("size_spec", [224, {"shortest_edge": 224}])
def test_resolve_accepts_shortest_edge_when_crop_pct_is_null(
    tmp_path: Path, size_spec: object
) -> None:
    resolved = config.resolve(
        _write_checkpoint_meta(tmp_path, processor_updates={"size": size_spec, "crop_pct": None})
    )
    assert resolved.image_size == 224
    assert resolved.resize_shortest_edge == 224


@pytest.mark.parametrize(
    ("model_updates", "processor_updates"),
    [
        ({"hidden_act": "relu"}, None),
        ({"num_channels": 1}, None),
        ({"pool_size": 2}, None),
        ({"depths": [2, 2, 6]}, None),
        ({"num_hidden_layers": 10}, None),
        ({"num_hidden_layers": 12.0}, None),
        ({"num_labels": 2.0}, None),
        ({"mlp_ratio": 1e308}, None),
        ({"mlp_ratio": 10**309}, None),
        ({"architecture": "Other"}, None),
        ({"id2label": {"0": "\ud800", "1": "clock"}}, None),
        ({"vocabulary_id": "\ud800"}, None),
        ({"use_layer_scale": "yes"}, None),
        ({"id2label": {"0": "a", "2": "b"}}, None),
        (None, {"resample": 2}),
        (None, {"resample": 3.0}),
        (None, {"crop_pct": 1.5}),
        (None, {"crop_pct": 1e-308}),
        (None, {"crop_pct": 1e-9}),
        (None, {"crop_pct": 10**309}),
        (None, {"rescale_factor": 10**309}),
        (None, {"crop_size": {"shortest_edge": 224}}),
        (None, {"do_normalize": False}),
        (None, {"image_std": [0.2, 0.0, 0.2]}),
        (None, {"crop_size": 200, "size": 224}),
        (None, {"size": 256}),
        (None, {"size": {"height": 224, "width": 224}, "crop_pct": None}),
        (None, {"size": {"height": 224, "width": 224.0}}),
        (None, {"size": {"shortest_edge": 224, "longest_edge": 448}}),
        (None, {"size": 2**31, "crop_size": 2**31, "crop_pct": None}),
    ],
)
def test_resolve_rejects_invalid_config(
    tmp_path: Path, model_updates: dict | None, processor_updates: dict | None
) -> None:
    _write_checkpoint_meta(
        tmp_path, model_updates=model_updates, processor_updates=processor_updates
    )
    with pytest.raises(ValueError):
        config.resolve(tmp_path)


def test_resolve_rejects_duplicate_json_keys_and_nul(tmp_path: Path) -> None:
    _write_checkpoint_meta(tmp_path)
    (tmp_path / "config.json").write_text('{"model_type":"poolformer","model_type":"poolformer"}')
    with pytest.raises(ValueError, match="duplicate"):
        config.resolve(tmp_path)
    (tmp_path / "config.json").write_bytes(b'{"model_type":"poolformer"}\x00')
    with pytest.raises(ValueError, match="NUL"):
        config.resolve(tmp_path)
