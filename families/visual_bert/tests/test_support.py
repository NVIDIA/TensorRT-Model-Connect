# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.visual_bert.support import TASK, describe


def test_pretraining_head_is_the_only_claimed_architecture():
    config = {"model_type": "visual_bert", "architectures": ["VisualBertForPreTraining"]}
    support = describe(ModelMetadata(config, {}))
    assert support is not None
    assert support.default_task == TASK
    assert support.tasks == (TASK,)
    config["architectures"] = ["VisualBertForQuestionAnswering"]
    assert describe(ModelMetadata(config, {})) is None
