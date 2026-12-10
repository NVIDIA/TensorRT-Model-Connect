# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import family_support

describe = family_support(
    model_types=("informer",),
    architectures=("InformerForPrediction",),
    tasks=("series_and_covariates_to_point_forecast",),
    default_task="series_and_covariates_to_point_forecast",
    default_precision="fp32",
)
