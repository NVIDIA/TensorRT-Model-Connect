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


def test_family_reference_adapter_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    for prof, adp in (
        ("lxmert-base-text-features", "families/lxmert/reference/adapter.py"),
        ("funnel-small", "families/funnel/reference/adapter.py"),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == adp
        assert (REPO / adp).is_file()
        assert m["absolute"][0]["pretokenize"] is True

    tfm = resolve_model("timesfm-2.5-200m", env)
    assert tfm["reference"]["adapter"] == "families/timesfm2_5/reference/adapter.py"
    assert tfm["reference"]["requirements"] == "families/timesfm2_5/requirements.txt"
    win = tfm["absolute"][0]["suite_definition"]["source"]["window"]
    assert win["context_length"] == 128 and win["prediction_length"] == 128

    exa = resolve_model("exaone-4-5-33b-bf16", env)
    assert exa["reference"]["adapter"] == "families/exaone4_5/reference/adapter.py"
    assert exa["reference"]["requirements"] == "families/exaone4_5/tests/requirements.txt"
    assert exa["absolute"][0]["suite_definition"]["request"] == {
        "max_new_tokens": 128,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "enable_thinking": False,
    }

    for prof, adp, req in (
        (
            "pp-ocrv6-medium-rec-fp32",
            "families/pp_ocrv6_rec/reference/adapter.py",
            "families/pp_ocrv6_rec/requirements.txt",
        ),
        (
            "pp-ocrv6-tiny-rec",
            "families/pp_ocrv6_tiny_rec/reference/adapter.py",
            "families/pp_ocrv6_tiny_rec/tests/requirements.txt",
        ),
    ):
        m = resolve_model(prof, env)
        assert m["reference"]["adapter"] == adp
        assert m["reference"]["requirements"] == req
        assert m["absolute"][0]["suite"] == "ocrbench-text"
        assert m["absolute"][0]["suite_definition"]["request"] == {"prompt": ""}
        if prof == "pp-ocrv6-medium-rec-fp32":
            assert m["absolute"][0]["suite_definition"]["letterbox"] == {"image": [320, 48]}
