# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, Variant

TASK = "audio_codebook_tokens_to_audio"
PRECISIONS = ("fp16", "fp32")


def describe(metadata):
    if metadata.model_type == "xcodec2" and "XCodec2Model" in metadata.architectures:
        return FamilySupport(
            tasks=(TASK,),
            default_task=TASK,
            default_precision="fp16",
            variants=(Variant(precision="fp16"), Variant(precision="fp32")),
        )
    return None
