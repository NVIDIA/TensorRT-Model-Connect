# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.mistral4.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_mistral4_instruction_task_has_a_default():
    support = describe(ModelMetadata(config={"model_type": "mistral4"}, model_index={}))
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_task == "conditional_text_generation"


def test_other_mistral_architectures_are_not_claimed():
    assert describe(ModelMetadata(config={"model_type": "mistral"}, model_index={})) is None
