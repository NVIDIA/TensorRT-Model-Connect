# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.mamba2 import support as mamba2_support
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_mamba2_support_resolves_model_type_and_architecture() -> None:
    family, support = resolve_family(
        ModelMetadata(
            {"model_type": "mamba2", "architectures": ["Mamba2ForCausalLM"]},
            {},
        )
    )
    assert family == "mamba2"
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "fp32"


def test_mamba2_support_resolves_by_architecture_alone() -> None:
    family, support = resolve_family(ModelMetadata({"architectures": ["Mamba2ForCausalLM"]}, {}))
    assert family == "mamba2"
    assert support.default_task == "text_continuation"


def test_mamba2_support_does_not_claim_unrelated_hybrid() -> None:
    assert (
        mamba2_support.describe(
            ModelMetadata({"model_type": "jamba", "architectures": ["JambaForCausalLM"]}, {})
        )
        is None
    )
