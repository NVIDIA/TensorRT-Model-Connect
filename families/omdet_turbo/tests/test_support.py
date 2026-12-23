# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support policy tests for OmDet-Turbo."""

from __future__ import annotations

from tensorrt_model_connect.model_support import ModelMetadata

from families.omdet_turbo.support import describe


def test_omdet_turbo_matches_exact_model_type() -> None:
    support = describe(ModelMetadata(config={"model_type": "omdet-turbo"}, model_index={}))
    assert support is not None
    assert support.tasks == ("image_text_to_boxes",)
    assert support.default_task == "image_text_to_boxes"
    assert support.default_precision == "fp16"


def test_omdet_turbo_matches_exact_architecture() -> None:
    support = describe(
        ModelMetadata(config={"architectures": ["OmDetTurboForObjectDetection"]}, model_index={})
    )
    assert support is not None
    assert support.tasks == ("image_text_to_boxes",)
    assert support.default_task == "image_text_to_boxes"


def test_omdet_turbo_rejects_unrelated_models() -> None:
    assert describe(ModelMetadata(config={"model_type": "rt_detr"}, model_index={})) is None
    assert describe(ModelMetadata(config={"model_type": "mm-grounding-dino"}, model_index={})) is None
    assert (
        describe(ModelMetadata(config={"architectures": ["RTDetrForObjectDetection"]}, model_index={}))
        is None
    )
    assert describe(ModelMetadata(config={}, model_index={})) is None
