# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.canine.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_accepts_only_the_base_architecture():
    base = describe(ModelMetadata({"model_type": "canine", "architectures": ["CanineModel"]}, {}))
    assert base is not None
    assert base.default_task == "text_to_token_features"
    assert base.tasks == ("text_to_token_features", "text_to_pooled_features")
    assert base.default_precision == "fp16"
    assert {(v.precision, v.quantization) for v in base.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "canine",
                    "architectures": ["CanineForQuestionAnswering"],
                },
                {},
            )
        )
        is None
    )
