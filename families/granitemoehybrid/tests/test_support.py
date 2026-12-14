# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.granitemoehybrid.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_granite_hybrid_identifies_the_checkpoint_and_default_task():
    metadata = ModelMetadata(
        config={"model_type": "granitemoehybrid", "architectures": ["GraniteMoeHybridForCausalLM"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "bf16"


def test_granite_moe_does_not_resolve_to_hybrid():
    metadata = ModelMetadata(
        config={"model_type": "granitemoe", "architectures": ["GraniteMoeForCausalLM"]},
        model_index={},
    )
    assert describe(metadata) is None
