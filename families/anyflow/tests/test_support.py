# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.anyflow.support import describe


def test_bidirectional_checkpoint_tasks() -> None:
    support = describe(ModelMetadata({}, {"_class_name": "AnyFlowPipeline"}))
    assert support is not None
    assert support.tasks == ("video_text_to_video_edit", "text_to_video")
    assert support.default_task == "video_text_to_video_edit"
    assert support.default_precision == "bf16"


def test_does_not_claim_wan_or_far() -> None:
    for pipeline in ("WanPipeline", "AnyFlowFARPipeline", "AnyFlowVideoPipeline"):
        assert describe(ModelMetadata({}, {"_class_name": pipeline})) is None
