# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import Variant, family_support

TASK = "masked_text_to_token_scores"
PRECISIONS = ("fp16", "fp32")

describe = family_support(
    model_types=("mra",),
    tasks=(TASK,),
    default_task=TASK,
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
