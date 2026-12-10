# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify checkpoints for Shap-E text-to-mesh generation."""

from tensorrt_model_connect.model_support import family_support

TASK = "text_to_mesh"

describe = family_support(
    pipeline_classes=("ShapEPipeline",),
    tasks=(TASK,),
    default_task=TASK,
)
