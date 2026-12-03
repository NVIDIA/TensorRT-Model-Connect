# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free model identity and default-task tests for cogvideo."""

from __future__ import annotations

import json
from pathlib import Path

from families.cogvideo.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family


def test_cogvideox_2b_resolves_to_this_family(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "CogVideoXPipeline", "_diffusers_version": "0.30.0.dev0"}),
        encoding="utf-8",
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "cogvideo"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "fp16"


def test_pipeline_class_alone_identifies_family() -> None:
    support = describe(ModelMetadata({}, {"_class_name": "CogVideoXPipeline"}))
    assert support is not None
    assert support.default_task == "text_to_video"
    assert support.default_precision == "fp16"


def test_unrelated_pipelines_are_not_claimed() -> None:
    for name in (
        "CogVideoXImageToVideoPipeline",
        "CogVideoXVideoToVideoPipeline",
        "CogVideoXFunControlPipeline",
        "WanPipeline",
    ):
        assert describe(ModelMetadata({}, {"_class_name": name})) is None
