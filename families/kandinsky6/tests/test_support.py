# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support resolution tests for kandinsky6."""

from __future__ import annotations

from families.kandinsky6.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_kandinsky6_checkpoint_has_one_owner() -> None:
    family, support = resolve_family(ModelMetadata({}, {"_class_name": "Kandinsky6TI2VAPipeline"}))
    assert family == "kandinsky6"
    assert support.tasks == ("text_to_audio_video", "initial_image_text_to_audio_video")
    assert support.default_task == "text_to_audio_video"
    assert support.default_precision == "bf16"
    assert len(support.variants) == 1
    assert support.variants[0].precision == "bf16"
    assert support.variants[0].quantization is None


def test_kandinsky6_support_rejects_other_kandinsky_and_sr_pipelines() -> None:
    for other in (
        "Kandinsky6SRPipeline",
        "Kandinsky5T2IPipeline",
        "Kandinsky3Pipeline",
        "KandinskyV22Pipeline",
        "KandinskyPipeline",
        "PikaH3FlexModularPipeline",
    ):
        assert describe(ModelMetadata({}, {"_class_name": other})) is None
    assert describe(ModelMetadata({"model_type": "kandinsky6"}, {})) is None
