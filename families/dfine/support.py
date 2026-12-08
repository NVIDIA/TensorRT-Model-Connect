# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("d_fine",),
    architectures=("DFineForObjectDetection",),
    tasks=("object_detection",),
    default_task="object_detection",
    default_precision="fp32",
)
