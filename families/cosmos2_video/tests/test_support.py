# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint ownership and automatic task selection require no model packages."""

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_has_one_owner():
    family, support = resolve_family(
        ModelMetadata({"model_size": "2b"}, {"_class_name": "Cosmos2VideoToWorldPipeline"})
    )
    assert family == "cosmos2_video"
    assert support.tasks == ("initial_image_text_to_video",)
    assert support.default_task == "initial_image_text_to_video"
