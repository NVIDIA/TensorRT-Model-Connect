# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

_describe = family_support(
    pipeline_classes=("Cosmos2VideoToWorldPipeline",),
    tasks=("initial_image_text_to_video",),
    default_task="initial_image_text_to_video",
    default_precision="fp32",
)


def describe(metadata):
    if metadata.config.get("model_size") != "2b":
        return None
    return _describe(metadata)
