# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BuildRequest contract tests for PoolFormer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.poolformer import model
from tensorrt_model_connect import BuildRequest


class _DummyWriter:
    def set_header(self, **_kwargs):
        raise AssertionError("set_header must not run for rejected requests")

    def add_bytes(self, *_args, **_kwargs):
        raise AssertionError("add_bytes must not run for rejected requests")

    def add_json(self, *_args, **_kwargs):
        raise AssertionError("add_json must not run for rejected requests")


def _request(tmp_path: Path, **overrides) -> BuildRequest:
    defaults = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "poolformer.bundle",
        "family": "poolformer",
        "task": "image_to_class_scores",
        "precision": "fp32",
        "backend": "trt",
    }
    defaults.update(overrides)
    return BuildRequest(**defaults)


def _write_minimal_meta(directory: Path) -> None:
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": "poolformer",
                "architectures": ["PoolFormerForImageClassification"],
                "num_channels": 3,
                "num_encoder_blocks": 2,
                "depths": [1, 1],
                "hidden_sizes": [8, 16],
                "patch_sizes": [3, 3],
                "strides": [2, 2],
                "padding": [1, 1],
                "pool_size": 3,
                "mlp_ratio": 2.0,
                "hidden_act": "gelu",
                "use_layer_scale": True,
                "id2label": {"0": "cat", "1": "dog"},
            }
        ),
        encoding="utf-8",
    )
    (directory / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "crop_pct": 0.9,
                "do_normalize": True,
                "do_resize_and_center_crop": True,
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
                "resample": 3,
                "size": 16,
                "crop_size": 16,
            }
        ),
        encoding="utf-8",
    )


def test_build_rejects_dynamic_kv_cache(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="poolformer does not support dynamic_kv_cache"):
        model.build(_request(tmp_path, dynamic_kv_cache=True), _DummyWriter())


@pytest.mark.parametrize(
    "overrides",
    [
        {"task": "text_continuation"},
        {"backend": "trt_rtx"},
        {"precision": "bf16"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"max_sequence_length": 4},
        {"video_num_frames": 2},
        {"quantization": "int8"},
        {"fp32_layers": (0,)},
        {"mtp_seq_len": 2},
        {"graph_transform": lambda _net, _idx: None},
    ],
)
def test_build_rejects_unsupported_request_options(tmp_path: Path, overrides: dict) -> None:
    with pytest.raises(ValueError, match="PoolFormer does not support"):
        model.build(_request(tmp_path, **overrides), _DummyWriter())


def test_build_rejects_mismatched_image_dimensions(tmp_path: Path) -> None:
    _write_minimal_meta(tmp_path)
    with pytest.raises(ValueError, match="square crop"):
        model.build(_request(tmp_path, image_height=32), _DummyWriter())
    with pytest.raises(ValueError, match="square crop"):
        model.build(_request(tmp_path, image_width=32), _DummyWriter())
