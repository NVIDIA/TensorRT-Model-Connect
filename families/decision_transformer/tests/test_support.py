# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.decision_transformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_trajectory_prediction_is_the_default_task():
    support = describe(ModelMetadata(config={"model_type": "decision_transformer",
        "architectures": ["DecisionTransformerModel"]}, model_index={}))
    assert support.tasks == ("trajectory_to_control_predictions",)
    assert support.default_task == "trajectory_to_control_predictions"


def test_unrelated_decoder_is_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "gpt2", "architectures": ["GPT2Model"]},
                                  model_index={})) is None
