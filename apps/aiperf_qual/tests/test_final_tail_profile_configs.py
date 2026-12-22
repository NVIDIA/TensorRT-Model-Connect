# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_final_tail_profiles_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    kimi = resolve_model("kimi-linear-48b-fp16", env)
    assert kimi["reference"]["adapter"] == "families/kimi_linear/reference/adapter.py"
    assert kimi["reference"]["requirements"] == "families/kimi_linear/tests/requirements.txt"

    bev = resolve_model("bevfusion-bev-fp8", env)
    assert bev["candidate"]["model_directory"] == "trtmc-reference/bevfusion-bev-fp8"
    assert bev["reference"]["prepare"] == "families/bevfusion/reference/prepare_fp8.py"

    ctrl = resolve_model("salesforce-ctrl", env)
    assert ctrl["candidate"]["build"]["max_sequence_length"] == 256

    ref = resolve_model("reformer-enwik8", env)
    assert ref["reference"]["adapter"] == "families/reformer/reference/adapter.py"
    assert ref["absolute"][0]["gate"]["checker"] == "families.reformer.reference.validation:check_continuation_parity"

    xc = resolve_model("xcodec2", env)
    assert xc["reference"]["adapter"] == "families/xcodec2/reference/adapter.py"
    assert xc["absolute"][0]["metric"] == "audio_parity"

    for nc in ("qwen4-35b-a3b-fp8", "pp-chart2table-fp32"):
        m = resolve_model(nc, env)
        assert m["reference"]["backend"] == "unsupported"
        assert m["reference"].get("not_covered")
