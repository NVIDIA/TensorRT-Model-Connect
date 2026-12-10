# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.flint.support import describe


def test_exact_family_ownership():
    metadata = ModelMetadata(
        config={"model_type": "flint", "architectures": ["FlintForCausalLM"]}, model_index={}
    )
    family, support = resolve_family(metadata)
    assert family == "flint"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "qwen3_moe"}, model_index={})) is None
