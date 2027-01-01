# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and default Task of the Reformer family, without TensorRT."""

from families.reformer.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_reformer_enwik8_has_one_owner_and_continues_text():
    metadata = ModelMetadata(
        config={"model_type": "reformer", "architectures": ["ReformerModelWithLMHead"]},
        model_index={},
        files=("config.json", "generation_config.json", "pytorch_model.bin"),
    )
    family, support = resolve_family(metadata)
    assert family == "reformer"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_reformer_architecture_alone_resolves_to_the_family():
    family, support = resolve_family(
        ModelMetadata(config={"architectures": ["ReformerModelWithLMHead"]}, model_index={})
    )
    assert family == "reformer"
    assert support.default_task == "text_continuation"


def test_non_lm_head_reformer_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "reformer", "architectures": ["ReformerForQuestionAnswering"]},
        model_index={},
    )
    assert describe(metadata) is None


def test_unrelated_model_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]},
        model_index={},
    )
    assert describe(metadata) is None
