# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.informer.support import describe


def test_owner():
    family, support = resolve_family(
        ModelMetadata(config={"model_type": "informer"}, model_index={})
    )
    assert family == "informer" and support.default_task == "series_and_covariates_to_point_forecast"
    assert describe(ModelMetadata(config={"model_type": "bert"}, model_index={})) is None
