# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata


def test_declares_text_continuation():
    from families.persimmon.support import describe

    support = describe(
        ModelMetadata(
            config={
                "model_type": "persimmon",
                "architectures": ["PersimmonForCausalLM"],
            },
            model_index={},
        )
    )
    assert support is not None
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"


@pytest.mark.parametrize(
    "model_type, architecture",
    [
        ("persimmon", "PersimmonForSequenceClassification"),
        ("fuyu", "FuyuForCausalLM"),
        ("fuyu", "PersimmonForCausalLM"),
    ],
)
def test_declines_other_model_types_and_heads(model_type, architecture):
    from families.persimmon.support import describe

    assert (
        describe(
            ModelMetadata(
                config={
                    "model_type": model_type,
                    "architectures": [architecture],
                },
                model_index={},
            )
        )
        is None
    )
