# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for MGP-STR."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("mgp-str", "mgp_str"),
    architectures=("MgpstrForSceneTextRecognition", "MGPSTRModel"),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp32",
    variants=(
        Variant(precision="fp32"),
        Variant(precision="fp16"),
        Variant(precision="bf16"),
    ),
)
