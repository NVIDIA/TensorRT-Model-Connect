# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint ownership and the public default Task."""

from families.pegasus_x.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant, resolve_family


def test_pegasus_x_conditional_generation_owner():
    metadata = ModelMetadata(
        {"model_type": "pegasus_x", "architectures": ["PegasusXForConditionalGeneration"]},
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "pegasus_x"
    assert support.default_task == "conditional_text_generation"
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_precision == "fp16"
    assert support.variants == (Variant("fp16"), Variant("fp32"))


def test_other_heads_do_not_resolve_to_pegasus_x():
    for model_type, architecture in (
        ("pegasus_x", "PegasusXModel"),
        ("pegasus", "PegasusForConditionalGeneration"),
        ("bigbird_pegasus", "BigBirdPegasusForConditionalGeneration"),
    ):
        assert (
            describe(
                ModelMetadata(
                    {"model_type": model_type, "architectures": [architecture]},
                    {},
                )
            )
            is None
        )
