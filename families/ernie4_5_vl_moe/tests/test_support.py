# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_ernie_vl_checkpoint_has_one_owner():
    checkpoint = ModelMetadata(
        {
            "model_type": "ernie4_5_moe_vl",
            "architectures": ["Ernie4_5_VLMoeForConditionalGeneration"],
        },
        {},
    )
    family, support = resolve_family(checkpoint)
    assert family == "ernie4_5_vl_moe"
    assert support.tasks == ("images_text_to_text", "video_text_to_text")
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "bf16"
