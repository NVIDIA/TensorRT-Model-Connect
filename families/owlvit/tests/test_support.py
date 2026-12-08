# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_owlvit_has_one_detection_owner():
    family, support = resolve_family(
        ModelMetadata({"model_type": "owlvit", "architectures": ["OwlViTForObjectDetection"]}, {})
    )
    assert family == "owlvit"
    assert support.tasks == ("image_text_to_boxes",)
    assert support.default_task == "image_text_to_boxes"
    assert support.default_precision == "fp16"
