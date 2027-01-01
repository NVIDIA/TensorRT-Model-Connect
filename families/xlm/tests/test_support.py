# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.xlm.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_dense_masked_model_resolves_without_claiming_causal_generation():
    metadata = ModelMetadata({"model_type": "xlm", "architectures": ["XLMWithLMHeadModel"]}, {})
    family, support = resolve_family(metadata)
    assert family == "xlm"
    assert support.default_task == "masked_text_to_token_scores"
    assert support.default_precision == "fp16"
    assert {(item.precision, item.quantization) for item in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }
    assert describe(ModelMetadata(dict(metadata.config, causal=True), {})) is None
