# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership of the UDOP conditional generation head."""

from tensorrt_model_connect.model_support import FamilySupport

_SUPPORT = FamilySupport(
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp32",
)


def describe(metadata):
    if (
        metadata.config.get("model_type") == "udop"
        and "UdopForConditionalGeneration" in metadata.architectures
    ):
        return _SUPPORT
    return None
