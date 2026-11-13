# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("timesfm2_5",), tasks=("time_series_forecast",),
    default_task="time_series_forecast", default_precision="fp32",
)
