# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for OmDet-Turbo."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("omdet-turbo",),
    architectures=("OmDetTurboForObjectDetection",),
    tasks=("image_text_to_boxes",),
    default_task="image_text_to_boxes",
    default_precision="fp16",
)
