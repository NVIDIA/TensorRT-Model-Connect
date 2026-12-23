# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Claim the converted PP-OCRv5 server recognition architecture."""
from tensorrt_model_connect.model_support import Variant, family_support

describe = family_support(model_types=("pp_ocrv5_server_rec",),
    architectures=("PPOCRV5ServerRecForTextRecognition",),
    tasks=("images_text_to_text",), default_task="images_text_to_text",
    default_precision="fp16", variants=(Variant(precision="fp16"), Variant(precision="fp32")))
