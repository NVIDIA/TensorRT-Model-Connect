# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_checkpoint_resolves_to_conditioned_forecast():
    family, support = resolve_family(
        ModelMetadata(
            config={
                "model_type": "time_series_transformer",
                "architectures": ["TimeSeriesTransformerForPrediction"],
            },
            model_index={},
        )
    )
    assert family == "time_series_transformer"
    assert support.default_task == "conditional_time_series_forecast"
    assert support.default_precision == "fp32"
