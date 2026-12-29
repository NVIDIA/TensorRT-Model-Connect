# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.rag.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_exact_owner_and_meaningful_default():
    support = describe(
        ModelMetadata(config={"architectures": ["RagSequenceForGeneration"]}, model_index={})
    )
    assert support.tasks == ("context_question_answering",)
    assert support.default_task == "context_question_answering"
    assert support.default_precision == "fp16"


def test_other_models_are_not_claimed():
    for name in ["BartForConditionalGeneration", "RagTokenForGeneration", "DPRQuestionEncoder"]:
        assert describe(ModelMetadata(config={"architectures": [name]}, model_index={})) is None
