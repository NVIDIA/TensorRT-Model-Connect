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


def test_inrepo_family_reference_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    rec = resolve_model("latin-pp-ocrv5-mobile-rec", env)
    assert rec["reference"]["adapter"] == "families/pp_ocrv5_mobile_rec/reference/adapter.py"
    assert rec["absolute"][0]["suite"] == "ocrbench-text"
    assert rec["absolute"][0]["suite_definition"]["request"] == {"prompt": ""}

    bb = resolve_model("latin-pp-ocrv5-mobile-backbone", env)
    assert bb["reference"]["adapter"] == "families/pp_ocrv5_mobile_rec/reference/adapter.py"
    assert bb["absolute"][0]["metric"] == "vector_parity"

    for prof, adp in (
        ("north-mini-code-1.0-bf16", "families/cohere2_moe/reference/adapter.py"),
        ("zaya1-8b-bf16", "families/zaya/reference/adapter.py"),
        ("minimax-m3.1-flash-bf16", "families/minimax_m3/reference/adapter.py"),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == adp
        assert m["reference"]["mode"] == "eager"

    ernie = resolve_model("ernie-4.5-vl-28b-a3b-thinking-ocr", env)
    assert ernie["reference"]["adapter"] == "families/ernie4_5_vl_moe/reference/adapter.py"
    assert ernie["absolute"][0]["suite_definition"]["letterbox"] == {"image": [392, 392]}
    ernie_req = ernie["absolute"][0]["suite_definition"]["request"]
    assert ernie_req["max_new_tokens"] == 64
    assert ernie_req["thinking_mode"] is False
    assert "enable_thinking" not in ernie_req
    assert "use_chat_template" not in ernie_req
