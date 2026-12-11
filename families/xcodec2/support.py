# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport

TASK = "audio_codebook_tokens_to_audio"


def describe(metadata):
    if metadata.model_type == "xcodec2" and "XCodec2Model" in metadata.architectures:
        return FamilySupport((TASK,), TASK, "fp32")
    return None
