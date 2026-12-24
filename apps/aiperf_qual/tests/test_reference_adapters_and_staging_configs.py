# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile configuration contracts for DeepSeek-V4, Higgs TTS 2, HyperCLOVAX, OLMo Hybrid, MiniCPM3,
Qwen4 MoE BF16, GOT-OCR 2.0, NeoMME image features, and Dia."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_family_reference_and_requirements_profiles_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)

    ds = resolve_model("deepseek-v4-flash-0731", env)
    assert ds["reference"]["mode"] == "eager"
    assert ds["reference"]["requirements"] == "families/deepseek_v4/requirements.txt"

    higgs = resolve_model("higgs-tts-2-3b-base", env)
    assert higgs["reference"]["adapter"] == "families/higgs_audio_v2/reference/adapter.py"
    assert higgs["reference"]["requirements"] == "families/higgs_audio_v2/requirements.txt"

    hclx = resolve_model("hyperclovax-seed-think-14b", env)
    assert hclx["reference"]["requirements"] == "families/hyperclovax/requirements.txt"
    assert hclx["reference"]["trust_remote_code"] is False

    olmo = resolve_model("olmo-hybrid-7b", env)
    assert olmo["reference"]["requirements"] == "families/olmo_hybrid/tests/requirements.txt"

    mcpm = resolve_model("minicpm3-4b", env)
    assert mcpm["reference"]["requirements"] == "families/minicpm3/tests/requirements.txt"
    assert mcpm["reference"]["trust_remote_code"] is True

    qwen4 = resolve_model("qwen4-35b-a3b-bf16", env)
    assert qwen4["reference"]["adapter"] == "families/qwen4_moe/reference/adapter.py"
    assert qwen4["reference"]["requirements"] == "families/qwen4_moe/tests/requirements.txt"

    got = resolve_model("got-ocr-2.0-hf-fp32", env)
    assert got["reference"]["adapter"] == "families/got_ocr2/reference/adapter.py"
    assert got["reference"]["requirements"] == "families/got_ocr2/requirements.txt"

    for name in ("neomme-260m-bf16", "neomme-260m-fp16"):
        neo = resolve_model(name, env)
        assert neo["reference"]["adapter"] == "families/neomme/reference/image_adapter.py"
        assert neo["absolute"][0]["suite"] == "neomme-image-feature-parity"

    dia = resolve_model("dia-1.6b-0626", env)
    assert dia["reference"]["adapter"] == "families/dia/reference/adapter.py"
    assert dia["reference"]["requirements"] == "families/dia/requirements.txt"
