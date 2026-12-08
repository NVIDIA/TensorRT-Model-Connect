# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GraniteMoE support resolution without an inference backend."""

from families.granitemoe.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_granitemoe_checkpoint_identity_and_default_task():
    metadata = ModelMetadata(
        config={"model_type": "granitemoe", "architectures": ["GraniteMoeForCausalLM"]},
        model_index={},
    )
    support = describe(metadata)
    assert support is not None
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "bf16"


def test_distinct_granite_architectures_have_separate_ownership():
    for model_type, architecture in (
        ("granite", "GraniteForCausalLM"),
        ("granitemoehybrid", "GraniteMoeHybridForCausalLM"),
        ("granitemoeshared", "GraniteMoeSharedForCausalLM"),
        ("granitemoe_swa", "GraniteMoeSWAForCausalLM"),
    ):
        assert (
            describe(
                ModelMetadata(
                    config={"model_type": model_type, "architectures": [architecture]},
                    model_index={},
                )
            )
            is None
        )
