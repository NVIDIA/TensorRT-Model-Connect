# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YOLOS discovery must work without importing the TensorRT builder."""

import json
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.yolos.support import describe


def test_yolos_small_manifest_matches_task_discovery():
    config = {"model_type": "yolos", "architectures": ["YolosForObjectDetection"]}
    family, support = resolve_family(ModelMetadata(config=config, model_index={}))
    manifest = json.loads((Path(__file__).parent / "manifests/yolos-small.json").read_text())
    assert family == manifest["family"] == "yolos"
    assert support.tasks == ("image_to_boxes",)
    assert support.default_task == manifest["task"] == "image_to_boxes"
    assert support.default_precision == "fp32"
    assert manifest["precision"] == "fp16"


def test_yolos_does_not_claim_detr():
    config = {"model_type": "detr", "architectures": ["DetrForObjectDetection"]}
    assert describe(ModelMetadata(config=config, model_index={})) is None
