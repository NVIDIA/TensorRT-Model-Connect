# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the PP-DocLayoutV2 checkpoint to the layout and detection tasks."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("pp_doclayout_v2",),
    architectures=("PPDocLayoutV2ForObjectDetection",),
    tasks=("document_layout", "image_to_boxes"),
    default_task="document_layout",
    default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32")),
)
