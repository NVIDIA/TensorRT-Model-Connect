# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity, manifest, and task-ownership tests for EdgeTAM."""

from __future__ import annotations

import json
from pathlib import Path

from families.edgetam.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"


def test_edgetam_support_matches_exact_identity() -> None:
    by_type = describe(ModelMetadata(config={"model_type": "edgetam"}, model_index={}))
    assert by_type is not None
    assert by_type.default_task == "image_points_to_masks"
    assert by_type.tasks == ("image_points_to_masks", "image_box_to_masks")
    assert by_type.default_precision == "fp32"
    assert {(v.precision, v.quantization) for v in by_type.variants} == {
        ("fp32", None),
        ("fp16", None),
    }

    by_arch = describe(ModelMetadata(config={"architectures": ["EdgeTamModel"]}, model_index={}))
    assert by_arch == by_type


def test_edgetam_support_rejects_unrelated_and_video_models() -> None:
    for cfg in (
        {"model_type": "edgetam_video", "architectures": ["EdgeTamVideoModel"]},
        {"model_type": "sam2", "architectures": ["Sam2Model"]},
        {"model_type": "sam", "architectures": ["SamModel"]},
        {"model_type": "edgetam_vision_model"},
        {},
    ):
        assert describe(ModelMetadata(config=cfg, model_index={})) is None


def test_edgetam_manifests_match_support_and_pin_revisions() -> None:
    paths = sorted(MANIFEST_DIR.glob("*.json"))
    assert len(paths) == 2
    seen_precisions = set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["family"] == "edgetam"
        assert data["task"] == "image_points_to_masks"
        assert data["hf_id"] == "onnx-community/EdgeTAM-ONNX"
        assert len(data["hf_revision"]) == 40
        assert data["tensor_parallel_size"] == 1
        seen_precisions.add(data["precision"])
        assert len(data["testcases"]) == 1
        case = data["testcases"][0]
        assert case["premerge"] is True
        image_path = path.parent.parent / case["test_image"]
        assert image_path.is_file()
    assert seen_precisions == {"fp32", "fp16"}
