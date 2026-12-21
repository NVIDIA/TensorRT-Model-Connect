# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ALIGN identity and default Task discovery."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.align.support import describe


def test_only_standalone_align_is_claimed():
    support = describe(ModelMetadata(config={"model_type": "align"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_image_to_relevance",)
    assert support.default_task == "text_image_to_relevance"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "efficientnet"}, model_index={})) is None
