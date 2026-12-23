# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile configuration contracts for ACE-Step XL Turbo, CLVP, LLaDA 2.1 Mini, and DiffusionGemma."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_music_clvp_and_diffusion_lm_profiles_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)

    ace = resolve_model("acestep-xl-turbo-bf16", env)
    assert ace["reference"]["adapter"] == "families/ace_step/reference/adapter.py"
    assert ace["reference"]["requirements"] == "families/ace_step/requirements.txt"
    assert ace["supplementary"] == []
    assert ace["absolute"][0]["suite"] == "acestep-xl-turbo-audio-parity"

    clvp = resolve_model("clvp-fp32", env)
    assert clvp["reference"]["adapter"] == "families/clvp/reference/adapter.py"
    assert clvp["reference"]["requirements"] == "families/clvp/requirements.txt"

    llada = resolve_model("llada2.1-mini", env)
    assert llada["reference"]["adapter"] == "families/llada2_moe/reference/adapter.py"
    assert llada["reference"]["requirements"] == "families/llada2_moe/requirements.txt"

    dg = resolve_model("diffusiongemma-26b-a4b-fp32-512", env)
    assert dg["reference"]["adapter"] == "families/diffusion_gemma/reference/adapter.py"
    assert dg["reference"]["requirements"] == "families/diffusion_gemma/requirements.txt"
