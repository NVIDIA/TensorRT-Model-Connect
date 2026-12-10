# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata
from families.k2_horizon.support import describe


def test_support_matches_only_the_independent_k2_identity() -> None:
    supported = ModelMetadata(
        config={
            "model_type": "k2_horizon",
            "architectures": ["K2HorizonForCausalLM"],
        },
        model_index={},
    )
    qwen = ModelMetadata(
        config={"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]},
        model_index={},
    )

    assert describe(supported).default_task == "text_continuation"
    assert describe(supported).default_precision == "bf16"
    assert describe(supported).tasks == ("text_continuation", "text_generation")
    assert describe(qwen) is None
