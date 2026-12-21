# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.zamba import support
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_routes_the_causal_lm_head():
    metadata = ModelMetadata({"model_type": "zamba", "architectures": ["ZambaForCausalLM"]}, {})
    family, result = resolve_family(metadata)
    assert family == "zamba"
    assert result.default_task == "text_continuation"
    assert result.tasks == ("text_continuation",)
    assert result.default_precision == "bf16"


def test_does_not_claim_other_heads():
    classifier = ModelMetadata(
        {"model_type": "zamba", "architectures": ["ZambaForSequenceClassification"]}, {}
    )
    zamba2 = ModelMetadata({"model_type": "zamba2", "architectures": ["Zamba2ForCausalLM"]}, {})
    assert support.describe(classifier) is None
    assert support.describe(zamba2) is None
