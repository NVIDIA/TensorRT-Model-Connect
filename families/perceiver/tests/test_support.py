# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.perceiver.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_language_checkpoint_resolves_to_masked_scores_only():
    metadata = ModelMetadata(
        {"model_type": "perceiver", "architectures": ["PerceiverForMaskedLM"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "perceiver"
    assert support.default_task == "masked_text_to_token_scores"
    assert support.default_precision == "fp16"
    assert [variant.precision for variant in support.variants] == ["fp16", "fp32"]
    assert (
        describe(
            ModelMetadata(
                dict(metadata.config, architectures=["PerceiverForImageClassificationLearned"]), {}
            )
        )
        is None
    )
