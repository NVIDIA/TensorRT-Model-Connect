# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for m2m_100."""

from tensorrt_model_connect.model_support import family_support


describe = family_support(
    model_types=("m2m100", "m2m_100", "nllb"),
    tasks=("text_translation",),
    default_task="text_translation",
)
