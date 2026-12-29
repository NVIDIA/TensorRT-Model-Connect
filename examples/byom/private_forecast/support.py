# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External family support declaration for the BYOM private_forecast example."""

from __future__ import annotations

from tensorrt_model_connect import FamilySupport, ModelMetadata


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if (
        metadata.model_type == "private_linear_forecast"
        and "model.safetensors" in metadata.files
    ):
        return FamilySupport(
            tasks=("series_to_point_forecast",),
            default_task="series_to_point_forecast",
            default_precision="fp32",
        )
    return None
