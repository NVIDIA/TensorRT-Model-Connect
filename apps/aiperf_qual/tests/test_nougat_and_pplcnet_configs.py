# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_nougat_and_pplcnet_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    nougat = resolve_model("nougat-base", env)
    assert nougat["reference"]["adapter"] == "families/nougat/reference/adapter.py"
    assert nougat["reference"]["requirements"] == "families/nougat/requirements.txt"
    assert nougat["absolute"][0]["suite"] == "ocrbench-text"
    assert nougat["absolute"][0]["suite_definition"]["request"] == {"prompt": "", "max_new_tokens": 32}

    pplcnet = resolve_model("pp-lcnet-x1-doc-ori", env)
    assert pplcnet["reference"]["adapter"] == "families/pp_lcnet/reference/adapter.py"
    assert (REPO / "families/pp_lcnet/reference/adapter.py").is_file()
    assert pplcnet["reference"]["requirements"] == "families/pp_lcnet/reference/requirements.txt"
    assert (REPO / "families/pp_lcnet/reference/requirements.txt").is_file()
    assert pplcnet["absolute"][0]["suite"] == "doc-orientation-parity"
    assert pplcnet["absolute"][0]["metric"] == "vector_parity"
    assert pplcnet["absolute"][0]["gate"]["field"] == "scores"
