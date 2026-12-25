# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GOT-OCR 2.0 owns its composite checkpoint identity."""

from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(
    model_types=("got_ocr2", "pp_chart2table"),
    architectures=("GotOcr2ForConditionalGeneration",),
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32"), Variant(precision="fp16", quantization="fp8")),
)
