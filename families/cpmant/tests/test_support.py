# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.cpmant.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("head", ["CPMAntForCausalLM", "CpmAntForCausalLM"])
def test_cpmant_causal_checkpoint_support(head):
    support = describe(ModelMetadata({"model_type": "cpmant", "architectures": [head]}, {}))
    assert support is not None
    assert support.default_task == "text_continuation"
    assert support.tasks == ("text_continuation",)
    assert support.default_precision == "fp16"
    assert {(variant.precision, variant.quantization) for variant in support.variants} == {
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    }


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "cpmant"},
        {"model_type": "cpmant", "architectures": ["CpmAntModel"]},
        {"model_type": "minicpm", "architectures": ["CpmAntForCausalLM"]},
    ],
)
def test_does_not_claim_other_checkpoints(config):
    assert describe(ModelMetadata(config, {})) is None
