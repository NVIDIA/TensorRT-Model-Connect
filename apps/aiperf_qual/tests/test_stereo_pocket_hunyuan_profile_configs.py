# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile configuration contracts for Fast-FoundationStereo FP8, Pocket TTS, and FastHunyuan."""

from __future__ import annotations

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "apps/aiperf_qual/config/models"


def _load(name: str) -> dict:
    return yaml.safe_load((MODELS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_fast_foundation_stereo_fp8_profile_wires_prepared_candidate_and_inherits_sibling() -> None:
    cfg = _load("fast-foundation-stereo-fp8")
    assert cfg["candidate"]["model_directory"] == "trtmc-reference/Fast-FoundationStereo"
    from trtmc_aiperf_qual.config import Environment
    from trtmc_aiperf_qual.models import resolve_model

    resolved = resolve_model("fast-foundation-stereo-fp8", Environment({"repo": str(REPO_ROOT)}))
    assert resolved["candidate"]["model_directory"] == "trtmc-reference/Fast-FoundationStereo"
    assert (
        resolved["reference"]["adapter"] == "families/fast_foundation_stereo/reference/adapter.py"
    )
    assert (
        resolved["reference"]["prepare"] == "families/fast_foundation_stereo/reference/prepare.py"
    )
    assert resolved["absolute"][0]["gate"]["max_mean_epe"] == 0.1


def test_pocket_tts_profile_wires_mlx_reference_adapter() -> None:
    cfg = _load("pocket-tts-en-fp32")
    assert cfg["reference"]["adapter"] == "families/pocket_tts/reference/adapter.py"
    assert cfg["reference"]["requirements"] == "families/pocket_tts/requirements.txt"
    assert cfg["reference"]["precision"] == "fp32"
    assert cfg["reference"]["mode"] == "eager"
    assert (REPO_ROOT / cfg["reference"]["adapter"]).is_file()


def test_fast_hunyuan_profile_wires_fixed_latent_video_parity_and_drops_long_prompts() -> None:
    cfg = _load("fast-hunyuan")
    assert cfg["reference"]["adapter"] == "families/hunyuan_video/reference/adapter.py"
    assert cfg["reference"]["requirements"] == "families/hunyuan_video/requirements.txt"
    assert cfg["reference"]["precision"] == "fp32"
    assert cfg["request"] == {
        "height": 64,
        "width": 64,
        "num_frames": 5,
        "num_steps": 2,
        "guidance_scale": 6.0,
        "cfg_scale": None,
    }
    assert cfg["supplementary"] == []
    assert cfg["absolute"] == ["hunyuan_video_fixed_latent_parity"]
    bench = cfg["benchmarks"]["hunyuan_video_fixed_latent_parity"]
    assert bench["gate"]["checker"] == (
        "families.hunyuan_video.reference.validation:check_hunyuan_video_parity"
    )
    assert (
        bench["suite_definition"]["source"]["module"]
        == "families/hunyuan_video/reference/inputs.py"
    )
    assert cfg["performance"]["suite"] == {"from_benchmark": "fast-hunyuan-fixed-latent"}
