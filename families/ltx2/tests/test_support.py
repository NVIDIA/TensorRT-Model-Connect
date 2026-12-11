# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact root-pipeline identity, independent of optional model dependencies."""

from families.ltx2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_root_pipeline_has_one_audio_video_owner():
    metadata = ModelMetadata(config={}, model_index={"_class_name": "LTX2Pipeline"})
    family, support = resolve_family(metadata)
    assert family == "ltx2"
    assert support.tasks == ("text_to_audio_video",)
    assert support.default_task == "text_to_audio_video"
    assert support.default_precision == "bf16"


def test_other_ltx_generations_and_refiners_are_not_owned():
    for name in ("LTXPipeline", "SanaPipeline", "LTX23Pipeline", "LTX2LatentUpsamplePipeline"):
        metadata = ModelMetadata(config={}, model_index={"_class_name": name})
        assert describe(metadata) is None


def test_transformer_subcomponent_is_not_a_complete_pipeline():
    metadata = ModelMetadata(config={"_class_name": "LTX2VideoTransformer3DModel"}, model_index={})
    assert describe(metadata) is None
