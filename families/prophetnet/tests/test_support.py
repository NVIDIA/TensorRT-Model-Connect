# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.prophetnet.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_owns_only_the_conditional_head():
    metadata = ModelMetadata(
        {"model_type": "prophetnet", "architectures": ["ProphetNetForConditionalGeneration"]}, {}
    )
    family = describe(metadata)
    assert family is not None
    assert family.default_task == "conditional_text_generation"
    assert family.tasks == ("conditional_text_generation",)
    assert family.default_precision == "fp16"
    assert [variant.precision for variant in family.variants] == ["fp16", "fp32"]
    assert (
        describe(
            ModelMetadata(
                {"model_type": "prophetnet", "architectures": ["ProphetNetForCausalLM"]}, {}
            )
        )
        is None
    )
