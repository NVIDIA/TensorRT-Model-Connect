# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.blenderbot_small.support import describe


def test_small_owns_only_conditional_generation():
    metadata = ModelMetadata(
        {
            "model_type": "blenderbot-small",
            "architectures": ["BlenderbotSmallForConditionalGeneration"],
        },
        {},
    )
    match = describe(metadata)
    assert match is not None
    assert match.tasks == ("conditional_text_generation",)
    assert match.default_task == "conditional_text_generation"
    assert match.default_precision == "fp16"
    assert [variant.precision for variant in match.variants] == ["fp16", "fp32"]

    metadata.config["architectures"] = ["BlenderbotSmallForCausalLM"]
    assert describe(metadata) is None
