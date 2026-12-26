# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.tapas.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_wtq_architecture_selects_context_question_answering():
    support = describe(
        ModelMetadata(config={"architectures": ["TapasForQuestionAnswering"]}, model_index={})
    )
    assert support is not None
    assert support.tasks == ("context_question_answering",)
    assert support.default_task == "context_question_answering"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }


def test_other_heads_are_outside_the_family():
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "tapas", "architectures": ["TapasForMaskedLM"]},
                model_index={},
            )
        )
        is None
    )
