# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from apps.aiperf_qual.trtmc_aiperf_qual.config import Environment


def test_fast_foundation_stereo_profiles_keep_middlebury_accuracy():
    from apps.aiperf_qual.trtmc_aiperf_qual import models

    env = Environment({"repo": str(Path(__file__).resolve().parents[3])})
    for name in ("fast-foundation-stereo", "fast-foundation-stereo-fp8"):
        profile = models.resolve_model(name, env)
        suite, = profile["absolute"]
        assert suite["metric"] == "disparity_parity"
        assert suite["suite_definition"]["suite"] == "middlebury-q-700-15"
        assert suite["gate"]["max_mean_epe"] == 0.1
        assert profile["performance"]["output_grader"] == "parity_numeric"
        assert profile["performance"]["output_grader_params"]["count_rtol"] == 0.01
