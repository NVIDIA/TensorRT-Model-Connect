# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    required_files=("modular_model_index.json", "echo15_full_dmd/checkpoint.json"),
    tasks=("text_to_audio_video",),
    default_task="text_to_audio_video",
)
