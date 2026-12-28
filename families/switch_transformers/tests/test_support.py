# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.switch_transformers.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_conditional_checkpoint_resolves_to_encoder_features():
    family, support = resolve_family(
        ModelMetadata(
            {
                "model_type": "switch_transformers",
                "architectures": ["SwitchTransformersForConditionalGeneration"],
            },
            {},
        )
    )
    assert family == "switch_transformers"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
    }
    assert (
        describe(
            ModelMetadata({"model_type": "t5", "architectures": ["T5ForConditionalGeneration"]}, {})
        )
        is None
    )
