# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_original_idefics_checkpoint_resolves_to_image_text_task():
    family, support = resolve_family(
        ModelMetadata({"model_type": "idefics", "architectures": ["IdeficsForVisionText2Text"]}, {})
    )
    assert family == "idefics"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
