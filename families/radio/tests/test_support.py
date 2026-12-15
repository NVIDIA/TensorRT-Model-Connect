# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free C-RADIO feature Task discovery."""

from families.radio.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def metadata(version="radio_v2.1", architecture="RADIOModel"):
    return ModelMetadata(
        {
            "architectures": [architecture],
            "version": version,
            "args": {"model": "vit_huge_patch16_224_mlpnorm"},
        },
        {},
    )


def test_resolve_only_released_topology():
    support = describe(metadata())
    assert support.default_task == "image_to_token_and_pooled_features"
    assert support.default_precision == "fp32"
    assert describe(metadata("c-radio_v4-so400m")) is None
    assert describe(metadata(architecture="RadioModel")) is None
