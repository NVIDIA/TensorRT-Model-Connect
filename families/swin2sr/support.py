# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned Swin2SR super-resolution support."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    architectures=("Swin2SRForImageSuperResolution",),
    tasks=("images_text_to_image_edit",),
    default_task="images_text_to_image_edit",
)
