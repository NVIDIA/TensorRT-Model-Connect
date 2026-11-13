# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.groupvit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_groupvit_resolves_to_its_text_token_features():
    metadata = ModelMetadata({"model_type": "groupvit", "architectures": ["GroupViTModel"]}, {})
    family, support = resolve_family(metadata)
    assert family == "groupvit"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert (
        describe(ModelMetadata(dict(metadata.config, architectures=["GroupViTVisionModel"]), {}))
        is None
    )
