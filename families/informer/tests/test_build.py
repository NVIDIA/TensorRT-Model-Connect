# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.informer.model import build


def test_invalid_profiles(tmp_path):
    for extra, error, message in (
        (dict(precision="fp16"), ValueError, "FP32"),
        (dict(dynamic_kv_cache=True), NotImplementedError, "dynamic_kv_cache"),
        (dict(max_sequence_length=60), ValueError, "61 historical"),
    ):
        args = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "test.bundle",
            family="informer",
            task="series_and_covariates_to_point_forecast",
            precision="fp32",
        )
        args.update(extra)
        with pytest.raises(error, match=message):
            build(BuildRequest(**args), None)
