# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from apps.aiperf_qual.trtmc_aiperf_qual.config import Environment, CONFIG_ROOT
from apps.aiperf_qual.trtmc_aiperf_qual.models import resolve_model
import yaml


@pytest.mark.parametrize(("name", "correlation", "relative_error"), [
    ("dpt-hybrid-midas", 0.998, 0.01),
    ("dpt-hybrid-midas-fp16", 0.998, 0.01),
])
def test_dpt_retains_depth_qualification(name, correlation, relative_error):
    env = Environment({"repo": str(Path(__file__).resolve().parents[3])})
    defaults = yaml.safe_load((CONFIG_ROOT / "tasks.yaml").read_text())["tasks"]["image_to_relative_depth"]
    assert not defaults.get("absolute")
    spec, = resolve_model(name, env)["absolute"]
    assert (spec["metric"], spec["suite"]) == ("depth_parity", "depth-parity")
    assert (spec["gate"]["min_correlation"], spec["gate"]["max_relative_error"]) == (
        correlation, relative_error,
    )
