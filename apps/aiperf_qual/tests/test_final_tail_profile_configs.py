# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment(
        {"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)}
    )


def test_final_tail_profiles_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    kimi = resolve_model("kimi-linear-48b-fp16", env)
    assert kimi["reference"]["adapter"] == "families/kimi_linear/reference/adapter.py"
    assert kimi["reference"]["requirements"] == "families/kimi_linear/requirements.txt"

    bev = resolve_model("bevfusion-bev-fp8", env)
    assert bev["candidate"]["model_directory"] == "trtmc-reference/bevfusion-bev-fp8"
    assert bev["reference"]["prepare"] == "families/bevfusion/reference/prepare_fp8.py"

    ctrl = resolve_model("salesforce-ctrl", env)
    assert ctrl["candidate"]["build"]["max_sequence_length"] == 256

    ref = resolve_model("reformer-enwik8", env)
    assert ref["reference"]["adapter"] == "families/reformer/reference/adapter.py"
    assert (
        ref["absolute"][0]["gate"]["checker"]
        == "families.reformer.reference.validation:check_continuation_parity"
    )

    xc = resolve_model("xcodec2", env)
    assert xc["reference"]["adapter"] == "families/xcodec2/reference/adapter.py"
    assert xc["absolute"][0]["metric"] == "audio_parity"

    qwen4 = resolve_model("qwen4-35b-a3b-fp8", env)
    assert qwen4["reference"]["adapter"] == "families/qwen4_moe_fp8/reference/adapter.py"
    assert qwen4["reference"]["requirements"] == "families/qwen4_moe_fp8/tests/requirements.txt"
    assert qwen4["reference"]["trust_remote_code"] is True
    assert qwen4["absolute"][0]["suite_definition"]["letterbox"] == {"image": [320, 320]}

    chart = resolve_model("pp-chart2table-fp32", env)
    assert chart["reference"]["adapter"] == "families/got_ocr2/reference/chart2table_adapter.py"
    assert chart["reference"]["requirements"] == "families/got_ocr2/requirements.txt"
    assert chart["absolute"][0]["suite"] == "ocrbench-text"
