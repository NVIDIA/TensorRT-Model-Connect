# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("hrm_text",), tasks=("text_generation",),
    default_task="text_generation", default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", quantization="fp8")),
)
