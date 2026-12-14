# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mochi checkpoint ownership and Task selection."""

import json

from families.mochi.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, load_model_metadata, resolve_family


def test_mochi_pipeline_resolves_to_text_to_video(tmp_path):
    index = tmp_path / "model_index.json"
    index.write_text(json.dumps({"_class_name": "MochiPipeline"}), encoding="utf-8")
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "mochi"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "bf16"


def test_does_not_claim_unrelated_diffusion_pipelines():
    assert describe(ModelMetadata({}, {"_class_name": "CogVideoXPipeline"})) is None
