# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.splinter.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_headless_checkpoint_metadata_resolves_to_features():
    metadata = ModelMetadata(
        {"model_type": "splinter", "architectures": ["SplinterForQuestionAnswering"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "splinter"
    assert support.tasks == ("text_to_token_features",)
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }
    assert (
        describe(ModelMetadata({"model_type": "bert", "architectures": ["BertModel"]}, {})) is None
    )
