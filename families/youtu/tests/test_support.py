# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.youtu.support import describe


def test_youtu_owner():
    metadata = ModelMetadata(config={"model_type": "youtu", "architectures": ["YoutuForCausalLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "youtu"
    assert support.default_task == "text_generation"
    assert support.default_precision == "fp16"
    assert {(variant.precision, variant.quantization) for variant in support.variants} == {
        ("fp16", None), ("fp32", None)}
    assert describe(ModelMetadata(config={"model_type": "deepseek_v2"}, model_index={})) is None
