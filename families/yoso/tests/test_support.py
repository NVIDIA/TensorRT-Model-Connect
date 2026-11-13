# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.yoso.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_masked_checkpoint_resolves_to_vocabulary_scores():
    metadata = ModelMetadata({"model_type": "yoso", "architectures": ["YosoForMaskedLM"]}, {})
    family, support = resolve_family(metadata)
    assert family == "yoso"
    assert support.default_task == "masked_text_to_token_scores"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                {"model_type": "yoso", "architectures": ["YosoForSequenceClassification"]}, {}
            )
        )
        is None
    )
