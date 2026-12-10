# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free semantic Task discovery for cosmos3."""

from families.cosmos3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_primary_task_matches_the_semantic_runtime():
    support = describe(ModelMetadata(config={"model_type": "cosmos3"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"


def test_cosmos3_edge_is_not_claimed():
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "cosmos3_edge"},
                model_index={"_class_name": "Cosmos3OmniDiffusersPipeline"},
            )
        )
        is None
    )


def test_nano_checkpoint_supports_video_generation():
    support = describe(
        ModelMetadata(
            config={"model_type": "cosmos3_nano"},
            model_index={"_class_name": "Cosmos3OmniDiffusersPipeline"},
        )
    )
    assert support is not None
    assert support.default_task == "text_to_video"
    assert support.tasks == ("text_to_video",)
