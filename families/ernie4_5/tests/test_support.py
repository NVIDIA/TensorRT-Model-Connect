# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.ernie4_5.support import describe


def test_dense_ernie_owner():
    metadata = ModelMetadata(config={"model_type": "ernie4_5", "architectures": ["Ernie4_5ForCausalLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "ernie4_5"
    assert support.default_task == "text_generation"
    assert support.default_precision == "bf16"
    assert {variant.precision for variant in support.variants} == {"bf16", "fp32"}
    assert describe(ModelMetadata(config={"model_type": "ernie4_5_moe"}, model_index={})) is None
