# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support discovery for standard LeRobot Pi 0 checkpoints."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata


TASK = "images_state_text_to_action_chunk"
_SUPPORT = FamilySupport(tasks=(TASK,), default_task=TASK, default_precision="fp32")


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.config.get("type") == "pi0":
        return _SUPPORT
    return None
