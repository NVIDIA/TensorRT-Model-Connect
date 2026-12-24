# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.timesfm2_5.support import describe


def test_timesfm2_5_owner():
    metadata = ModelMetadata(config={"model_type": "timesfm2_5", "architectures": ["TimesFm2_5ModelForPrediction"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "timesfm2_5"
    assert support.default_task == "time_series_forecast"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "timesfm"}, model_index={})) is None
