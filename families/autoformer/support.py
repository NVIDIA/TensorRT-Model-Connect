# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forecast Task discovery for the Autoformer family."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    architectures=("AutoformerForPrediction",),
    tasks=("series_to_point_forecast",),
    default_task="series_to_point_forecast",
)
