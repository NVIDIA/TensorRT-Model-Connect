# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the checkpoint and its declared Task without loading a backend."""

from families.cohere2_moe.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_cohere2_moe_identity_and_task():
    result = describe(
        ModelMetadata(
            config={"model_type": "cohere2_moe", "architectures": ["Cohere2MoeForCausalLM"]},
            model_index={},
        )
    )
    assert result is not None
    assert result.tasks == ("text_continuation",)
    assert result.default_task == "text_continuation"
    assert result.default_precision == "bf16"


def test_dense_cohere2_has_a_separate_identity():
    dense = {"model_type": "cohere2", "architectures": ["Cohere2ForCausalLM"]}
    assert describe(ModelMetadata(config=dense, model_index={})) is None
