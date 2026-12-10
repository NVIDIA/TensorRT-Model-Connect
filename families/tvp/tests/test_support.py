# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.tvp.support import TASK, describe


def test_discover_video_grounding():
    metadata = ModelMetadata(
        config={"model_type": "tvp", "architectures": ["TvpForVideoGrounding"]},
        model_index={},
        files=("tokenizer.json", "preprocessor_config.json"),
    )
    match = describe(metadata)
    assert match is not None
    assert match.tasks == (TASK,)
    assert match.default_task == TASK
    assert match.default_precision == "fp32"


def test_reject_unrelated_model():
    files = ("tokenizer.json", "preprocessor_config.json")
    assert describe(ModelMetadata({"model_type": "videomae"}, {}, files)) is None
    assert describe(ModelMetadata({"model_type": "tvp", "architectures": ["TvpModel"]}, {}, files)) is None
