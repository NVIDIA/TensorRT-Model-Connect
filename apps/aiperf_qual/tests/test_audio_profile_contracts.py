# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_audio_profile_contracts_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    moonshine = resolve_model("moonshine-tiny", env)["absolute"][0]["suite_definition"]
    assert moonshine["source"]["audio_sample_rate"] == 16000
    assert moonshine["source"]["max_audio_seconds"] == 16.0
    assert moonshine["source"]["pad_audio_samples"] == 256000
    assert moonshine["request"]["max_new_tokens"] == 96

    kyutai = resolve_model("kyutai-stt-2.6b-en-trfs", env)["absolute"][0]["suite_definition"]
    assert kyutai["source"]["audio_sample_rate"] == 24000
    assert kyutai["source"]["max_audio_seconds"] == 25.0
    assert kyutai["request"]["max_new_tokens"] == 384
