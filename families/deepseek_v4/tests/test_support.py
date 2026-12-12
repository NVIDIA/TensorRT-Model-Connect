# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free identity and task support tests for DeepSeek-V4."""

from __future__ import annotations

from tensorrt_model_connect.model_support import ModelMetadata

from families.deepseek_v4.support import describe


def _meta(config: dict) -> ModelMetadata:
    return ModelMetadata(config=config, model_index={})


def test_matches_deepseek_v4_causal_lm() -> None:
    desc = describe(
        _meta({"model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"]})
    )
    assert desc is not None
    assert desc.tasks == ("text_continuation",)
    assert desc.default_task == "text_continuation"
    assert desc.default_precision == "bf16"


def test_matches_by_model_type_or_architecture_only() -> None:
    assert describe(_meta({"model_type": "deepseek_v4"})) is not None
    assert describe(_meta({"model_type": "deepseek_v4", "architectures": []})) is not None
    assert describe(_meta({"architectures": ["DeepseekV4ForCausalLM"]})) is not None


def test_rejects_unrelated_or_base_only_identities() -> None:
    assert describe(_meta({"model_type": "deepseek_v2"})) is None
    assert describe(_meta({"model_type": "deepseek_v3"})) is None
    assert (
        describe(_meta({"model_type": "deepseek_v4", "architectures": ["DeepseekV4Model"]})) is None
    )
    assert describe(_meta({"model_type": False, "architectures": ["DeepseekV4ForCausalLM"]})) is None
    assert describe(_meta({"model_type": "deepseek_v4", "architectures": None})) is None
    assert (
        describe(
            _meta(
                {
                    "model_type": "deepseek_v4",
                    "architectures": ["DeepseekV4ForCausalLM", "LlamaForCausalLM"],
                }
            )
        )
        is None
    )
    assert describe(_meta({})) is None
