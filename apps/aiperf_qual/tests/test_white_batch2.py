# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]

_REQUIREMENTS_PROFILES = {
    "biogpt": "families/biogpt/requirements.txt",
    "deepseek-v4-flash-0731": "families/deepseek_v4/requirements.txt",
    "diffusiongemma-26b-a4b-fp32-512": "families/diffusion_gemma/requirements.txt",
    "exaone4-32b": "families/exaone4/requirements.txt",
    "fastspeech2-conformer-fp32": "families/fastspeech2_conformer/requirements.txt",
    "granite-vision-4.1-4b": "families/granite4_vision/requirements.txt",
    "higgs-tts-2-3b-base": "families/higgs_audio_v2/requirements.txt",
    "hrm-text-1b": "families/hrm_text/requirements.txt",
    "pp-ocrv6-medium-rec-fp32": "families/pp_ocrv6_rec/requirements.txt",
}


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_batch2_family_requirements_profiles_bind_existing_requirements_files(tmp_path):
    env = _env(tmp_path)
    for profile, expected_req in _REQUIREMENTS_PROFILES.items():
        resolved = resolve_model(profile, env)
        assert (resolved.get("reference") or {}).get("requirements") == expected_req
        assert (REPO / expected_req).is_file()


def test_batch2_vlm_and_ctc_asr_profiles_match_family_request_contracts(tmp_path):
    env = _env(tmp_path)

    data2vec = resolve_model("data2vec-audio-base-960h", env)
    assert data2vec["absolute"][0]["suite_definition"]["request"] == {}

    for raw_vlm in ("git-base", "idefics2-8b", "instructblip-flan-t5-xl", "kosmos-2-patch14-224"):
        req = resolve_model(raw_vlm, env)["absolute"][0]["suite_definition"]["request"]
        assert req["use_chat_template"] is False
        assert "enable_thinking" not in req

    idefics = resolve_model("idefics-80b-instruct", env)["absolute"][0]["suite_definition"]["request"]
    assert idefics == {"max_new_tokens": 128, "do_sample": False}

    for dsvl in ("deepseek-vl-1.3b-chat", "deepseek-vl-7b-chat"):
        req = resolve_model(dsvl, env)["absolute"][0]["suite_definition"]["request"]
        assert req == {"max_new_tokens": 128, "temperature": 0.0}

    for glm in ("glm4.1v-9b-thinking", "glm4.5v"):
        req = resolve_model(glm, env)["absolute"][0]["suite_definition"]["request"]
        assert req["temperature"] == 1.0
        assert req["top_k"] == 1
        assert req["enable_thinking"] is True
