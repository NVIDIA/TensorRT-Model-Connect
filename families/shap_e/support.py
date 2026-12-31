# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify checkpoints for Shap-E text-to-mesh generation."""

from tensorrt_model_connect.model_support import Variant, family_support

TASK = "text_to_mesh"
PRECISIONS = ("fp16", "fp32")

describe = family_support(
    pipeline_classes=("ShapEPipeline",),
    tasks=(TASK,),
    default_task=TASK,
    default_precision="fp16",
    variants=(Variant(precision="fp16"), Variant(precision="fp32")),
)
