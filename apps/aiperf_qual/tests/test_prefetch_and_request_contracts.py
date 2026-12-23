# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for hf_dependencies prefetching, plugin integer parsing, and profile request contracts."""

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_plugins.benchmarks import _int
from trtmc_aiperf_qual.bundles import _download_targets, _downloads
from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_download_targets_include_multi_revision_manifest_hf_dependencies(tmp_path: Path) -> None:
    env = _env(tmp_path)
    cosmos = resolve_model("cosmos-transfer25-edge", env)
    targets = _download_targets(cosmos)
    assert (
        "nvidia/Cosmos-Transfer2.5-2B",
        "e81bab26e9b495d1778504f460519e2689306a0b",
    ) in targets
    assert (
        "nvidia/Cosmos-Transfer2.5-2B",
        "8af466a4bbd893916cb24c7b232f2d83034fb6f4",
    ) in targets
    assert (
        "nvidia/Cosmos-1.0-Guardrail",
        "cf03c0395fac8c4de386c0bdab12cc4fc8d66362",
    ) in targets
    assert "Qwen/Qwen3Guard-Gen-0.6B" in _downloads(cosmos)

    vibe = resolve_model("vibevoice-1.5b", env)
    assert (
        "Qwen/Qwen2.5-1.5B",
        "8faed761d45a263340a0528343f099c05c9a4323",
    ) in _download_targets(vibe)

    internlm = resolve_model("internlm2-1.8b", env)
    assert ("internlm/internlm2-step-prover", None) in _download_targets(internlm)


def test_benchmark_int_helper_treats_none_string_as_unset() -> None:
    assert _int({}, "X") is None
    assert _int({"X": ""}, "X") is None
    assert _int({"X": "None"}, "X") is None
    assert _int({"X": " none "}, "X") is None
    assert _int({"X": "512"}, "X") == 512


def test_pretokenized_encoders_and_task_request_overrides_resolve(tmp_path: Path) -> None:
    env = _env(tmp_path)
    for profile in (
        "blenderbot-400m-distill",
        "groupvit-gcc-yfcc-text",
        "switch-base-8",
        "umt5-small-mic",
        "vela3-fast-backbone",
    ):
        resolved = resolve_model(profile, env)
        assert resolved["absolute"][0]["pretokenize"] is True

    emu3 = resolve_model("emu3-chat-hf", env)
    assert emu3["absolute"][0]["suite_definition"]["letterbox"] == {"image": [512, 512]}

    fuyu = resolve_model("fuyu-8b-bf16", env)
    assert "temperature" not in fuyu["absolute"][0]["suite_definition"]["request"]

    granite = resolve_model("granite-vision-4.1-4b", env)
    req = granite["absolute"][0]["suite_definition"]["request"]
    assert req["temperature"] == 0.0
    assert "top_p" not in req and "top_k" not in req

    north = resolve_model("north-micro-vision-instruct", env)
    assert "top_k" not in north["absolute"][0]["suite_definition"]["request"]

    s2t = resolve_model("s2t-small-librispeech-asr", env)
    assert s2t["absolute"][0]["suite_definition"]["request"]["max_new_tokens"] == 192

    diar = resolve_model("nemotron-3-diarization", env)
    assert "max_new_tokens" not in diar["absolute"][0]["suite_definition"]["request"]

    pika = resolve_model("pika-h3-flex", env)
    assert pika["catalog_request"].get("height") is None
    assert pika["catalog_request"].get("width") is None

    joyai = resolve_model("joyai-image-edit", env)
    assert joyai["catalog_request"]["cfg_scale"] == 4.0
    assert joyai["catalog_request"]["guidance_scale"] is None

    longcat = resolve_model("longcat-image-edit", env)
    assert longcat["catalog_request"]["height"] is None
    assert longcat["catalog_request"]["width"] is None
