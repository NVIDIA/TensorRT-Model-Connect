# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_zamba_xlstm_dbrx_and_requirements_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    for prof, req in (
        ("zamba2-7b-instruct", "families/zamba2/requirements.txt"),
        ("solar-open-100b", "families/solar_open/requirements.txt"),
        ("openbmb-cpm-ant-10b", "families/cpmant/requirements.txt"),
        ("north-micro-vision-instruct", "families/cohere_compass/tests/requirements.txt"),
    ):
        assert resolve_model(prof, env)["reference"]["requirements"] == req

    assert resolve_model("zamba-7b-v1", env)["reference"]["adapter"] == "families/zamba/reference/adapter.py"
    assert resolve_model("nx-ai-xlstm-7b", env)["reference"]["adapter"] == "families/xlstm/reference/adapter.py"
    for dbrx in ("tiny-dbrx", "tiny-dbrx-fp32"):
        assert resolve_model(dbrx, env)["reference"]["adapter"] == "families/dbrx/reference/adapter.py"
