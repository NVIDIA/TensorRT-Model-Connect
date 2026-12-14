# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and public task for the Google BiT classifier."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata

TASK = "image_to_class_scores"
ARCHITECTURE = "BitForImageClassification"
_SUPPORT = FamilySupport(tasks=(TASK,), default_task=TASK, default_precision="fp32")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type.lower() == "bit" and ARCHITECTURE.lower() in {
        value.lower() for value in metadata.architectures
    }:
        return _SUPPORT
    return None
