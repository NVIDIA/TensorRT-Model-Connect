# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path


TEST_ROOT = Path(__file__).resolve().parent


def test_nllb_case_keeps_the_explicit_english_to_french_contract() -> None:
    manifest = json.loads((TEST_ROOT / "manifests/nllb-200.json").read_text(encoding="utf-8"))
    case = manifest["testcases"][0]
    assert case["source_language"] == "eng_Latn"
    assert case["source_language_token_id"] == 256047
    assert case["target_language"] == "fra_Latn"
    assert case["forced_bos_token_id"] == 256057

    runner = (TEST_ROOT / "test_e2e.py").read_text(encoding="utf-8")
    assert '"--source-language-token-id"' in runner
    assert '"--forced-bos-token-id"' in runner
    assert "forced_bos_token_id=forced_bos_token_id" in runner


def test_translation_profiles_keep_the_original_flores_gate_and_catalog_performance():
    from apps.aiperf_qual.trtmc_aiperf_qual import models
    from apps.aiperf_qual.trtmc_aiperf_qual.config import Environment

    repo = TEST_ROOT.parents[2]
    for name in ("nllb-200-distilled-600m", "nllb-200-distilled-600m-fp8"):
        resolved = models.resolve_model(name, Environment({"repo": str(repo)}))
        (suite,) = resolved["absolute"]
        assert suite["suite"] == "flores200-en-fr" and suite["metric"] == "chrf"
        assert suite["gate"]["margin"] == 1.0
        definition = suite["suite_definition"]
        assert definition["selection"]["count"] == 1012
        assert definition["fields"] == {"source_text": "prompt"}
        assert definition["request"]["source_language"] == "eng_Latn"
        assert definition["request"]["target_language"] == "fra_Latn"
        assert resolved["reference"]["adapter"] == "families/m2m_100/reference/adapter.py"
        performance = resolved["performance"]
        assert performance["suite"]["source"]["profile"] == name
        assert performance["output_grader"] == "parity_token_exact"
        assert performance["output_grader_params"]["min_prefix"] == 8
        assert performance["output_grader_params"]["accept_equal_text"] is True
