# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from trtmc_aiperf_qual.config import Environment
from trtmc_aiperf_qual.models import resolve_model

REPO = Path(__file__).resolve().parents[3]


def _env(tmp_path: Path) -> Environment:
    return Environment({"repo": str(REPO), "serve_python": "python3", "hf_datasets_cache": str(tmp_path)})


def test_paddle_detectors_slanext_and_shieldgemma2_configs_resolve_cleanly(tmp_path):
    env = _env(tmp_path)

    for prof, fam, req, min_iou, max_diff in (
        ("pp-doclayout-v2-boxes", "pp_doclayout_v2", "families/pp_doclayout_v2/tests/requirements.txt", 0.9, 0.02),
        ("pp-ocrv5-server-det", "pp_ocrv5_server_det", "families/pp_ocrv5_server_det/tests/requirements.txt", 0.95, 0.015),
        ("pp-ocrv6-medium-det", "pp_ocrv6_medium_det", "families/pp_ocrv6_medium_det/tests/requirements.txt", 0.95, 0.015),
        ("pp-ocrv6-tiny-det", "pp_ocrv6_small_det", "families/pp_ocrv6_small_det/tests/requirements.txt", 0.95, 0.015),
    ):
        m = resolve_model(prof, env)
        adp = f"families/{fam}/reference/adapter.py"
        assert m["reference"]["adapter"] == adp
        assert m["reference"]["requirements"] == req
        assert (REPO / adp).is_file()
        assert m["absolute"][0]["metric"] == "family_parity"
        gate = m["absolute"][0]["gate"]
        assert gate["checker"] == f"families.{fam}.reference.validation:check_box_parity"
        assert gate["min_iou"] == min_iou
        assert gate["max_score_diff"] == max_diff

    sla = resolve_model("slanext-wired-fp32", env)
    assert sla["reference"]["adapter"] == "families/slanext/reference/adapter.py"
    assert sla["absolute"][0]["gate"]["checker"] == "families.slanext.reference.validation:check_table_structure_parity"
    assert sla["absolute"][0]["suite_definition"]["request"] == {"prompt": ""}

    sg = resolve_model("shieldgemma-2-4b-it", env)
    assert sg["reference"]["adapter"] == "families/shieldgemma2/reference/adapter.py"
    gate = sg["absolute"][0]["gate"]
    assert gate["checker"] == "families.shieldgemma2.reference.validation:check_policy_probabilities"
    assert gate["max_abs_diff"] == 0.02
    assert gate["max_log_odds_diff"] == 0.5
