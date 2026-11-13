# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.imagegpt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_legacy_checkpoint_resolves_to_image_features():
    family, support = resolve_family(ModelMetadata({"model_type": "imagegpt"}, {}))
    assert family == "imagegpt"
    assert support.default_task == "image_to_token_features"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                {"model_type": "imagegpt", "architectures": ["ImageGPTForImageClassification"]}, {}
            )
        )
        is None
    )
