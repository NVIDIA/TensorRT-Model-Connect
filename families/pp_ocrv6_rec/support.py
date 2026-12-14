# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Claim the converted PP-OCRv6 recognition architecture."""
from tensorrt_model_connect.model_support import family_support

describe = family_support(model_types=("pp_ocrv6_small_rec",),
    architectures=("PPOCRV6SmallRecForTextRecognition",),
    tasks=("images_text_to_text",), default_task="images_text_to_text")
