# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for null serving overrides, Llama 4 Scout / OmniGen adapters, Dia RMS-ratio gate,
and short-context / custom-tokenizer continuation parity profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.gold_metrics import family_parity
from trtmc_aiperf_qual.models import resolve_model
from trtmc_aiperf_qual.suites import unstated_defaults
from trtmc_perf_serving.profiles import resolve_profile

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_null_overrides_strip_build_geometry_from_serving_base_request() -> None:
    default_profile = resolve_profile(
        "joyai-image-edit", manifest_root=REPO / "families", request_optional=True
    )
    assert default_profile.base_request["height"] == 1024
    suppressed = resolve_profile(
        "joyai-image-edit",
        manifest_root=REPO / "families",
        request_optional=True,
        overrides={
            "request.height": None,
            "request.width": None,
            "request.guidance_scale": None,
            "request.cfg_scale": 4.0,
        },
    )
    assert "height" not in suppressed.base_request
    assert "width" not in suppressed.base_request
    assert "guidance_scale" not in suppressed.base_request
    assert suppressed.base_request["cfg_scale"] == 4.0
    assert (
        unstated_defaults(
            {"prompt": "cat", "media_type": "video"},
            "generate_image",
            {
                "num_frames": None,
                "height": None,
                "width": None,
                "num_steps": None,
                "guidance_scale": None,
            },
        )
        == []
    )


def test_dia_waveform_parity_rejects_attenuated_candidate(tmp_path: Path) -> None:
    t = np.linspace(0.0, 1.0, 4410, dtype=np.float32)
    ref = 0.006 * np.sin(2.0 * np.pi * 440.0 * t)
    attenuated = 0.1 * ref
    ref_path = tmp_path / "ref.npy"
    cand_path = tmp_path / "cand.npy"
    np.save(ref_path, ref)
    np.save(cand_path, attenuated)
    gate = {
        "checker": "families.dia.reference.validation:check_dia_waveform_parity",
        "sample_rate": 44100,
        "min_rms": 0.0001,
        "min_rms_ratio": 0.85,
        "max_rms_ratio": 1.15,
        "min_cosine": 0.999,
        "max_abs_error": 0.01,
    }
    passed, detail = family_parity(
        {"artifact": str(cand_path), "artifact_directory": str(tmp_path), "sample_rate": 44100},
        {"artifact": str(ref_path), "artifact_directory": str(tmp_path), "sample_rate": 44100},
        gate,
    )
    assert passed is False
    assert "RMS ratio" in detail


def test_remaining_tail_profiles_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)

    llama4 = resolve_model("llama-4-scout-17b-16e-instruct-bf16", env)
    assert llama4["reference"]["adapter"] == "families/llama4/reference/adapter.py"
    req = llama4["absolute"][0]["suite_definition"]["request"]
    assert not any(k in req for k in ("temperature", "top_k", "top_p"))

    omnigen = resolve_model("omnigen-v1-edit", env)
    assert omnigen["reference"]["adapter"] == "families/omnigen/reference/adapter.py"

    fuyu = resolve_model("fuyu-8b-bf16", env)
    assert fuyu["reference"]["precision"] == "fp32"
    assert "top_p" not in fuyu["absolute"][0]["suite_definition"]["request"]

    north = resolve_model("north-micro-vision-instruct", env)
    assert "top_p" not in north["absolute"][0]["suite_definition"]["request"]

    for name, expected_frames in (
        ("cosmos-transfer25-edge", 9),
        ("cosmos-transfer25-edge-93", 93),
    ):
        c = resolve_model(name, env)
        assert c["catalog_request"] == {
            "height": None,
            "width": None,
            "num_frames": expected_frames,
        }
        assert c["reference"]["options"]["height"] > 0

    joyai = resolve_model("joyai-image-edit", env)
    assert joyai["catalog_request"]["height"] is None
    assert joyai["catalog_request"]["width"] is None

    pika = resolve_model("pika-h3-flex", env)
    assert pika["catalog_request"]["num_frames"] is None

    cpmant = resolve_model("openbmb-cpm-ant-10b", env)
    assert cpmant["absolute"][0]["pretokenize"] is True

    for name in (
        "biogpt",
        "chinese-babylm-nanochat-d22-step10000",
        "nx-ai-xlstm-7b",
        "openbmb-cpm-ant-10b",
        "solar-open-100b",
        "llada2.1-mini",
    ):
        resolved = resolve_model(name, env)
        assert resolved["absolute"][0]["metric"] == "text_parity"
