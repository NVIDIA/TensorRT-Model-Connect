# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support policy tests for the Aria model family."""

from families.aria.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_matches_aria_model_type_and_architecture():
    desc = describe(
        ModelMetadata(
            config={"model_type": "aria", "architectures": ["AriaForConditionalGeneration"]},
            model_index={},
        )
    )
    assert desc is not None
    assert desc.tasks == ("images_text_to_text",)
    assert desc.default_task == "images_text_to_text"
    assert desc.default_precision == "bf16"


def test_matches_aria_by_model_type_alone():
    desc = describe(ModelMetadata(config={"model_type": "aria"}, model_index={}))
    assert desc is not None
    assert desc.default_task == "images_text_to_text"


def test_matches_aria_by_architecture_alone():
    desc = describe(
        ModelMetadata(config={"architectures": ["AriaForConditionalGeneration"]}, model_index={})
    )
    assert desc is not None
    assert desc.default_task == "images_text_to_text"


def test_does_not_claim_unrelated_models():
    for config in (
        {},
        {"model_type": "idefics3", "architectures": ["Idefics3ForConditionalGeneration"]},
        {"model_type": "aria_text", "architectures": ["AriaTextForCausalLM"]},
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None
