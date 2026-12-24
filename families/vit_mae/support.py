# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("vit_mae",), tasks=("image_to_token_features",),
    default_task="image_to_token_features", default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", "fp8")),
)
