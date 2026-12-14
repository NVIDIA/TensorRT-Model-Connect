# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_glm4_moe_resolves_to_one_bf16_text_continuation_owner():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "glm4_moe", "architectures": ["Glm4MoeForCausalLM"]},
            model_index={},
        )
    )
    assert family == "glm4_moe"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"


def test_non_causal_glm4_moe_head_does_not_resolve():
    from families.glm4_moe.support import describe

    metadata = ModelMetadata(
        config={"model_type": "glm4_moe", "architectures": ["Glm4MoeModel"]},
        model_index={},
    )
    assert describe(metadata) is None
