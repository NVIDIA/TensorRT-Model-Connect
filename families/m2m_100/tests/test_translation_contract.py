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


def test_reference_rejects_invalid_requests_before_tokenization_and_recovers(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pytest

    from families.m2m_100.reference.adapter import Adapter

    class RequestError(Exception):
        pass

    adapter = Adapter.__new__(Adapter)
    adapter.languages = {"eng_Latn", "fra_Latn"}
    adapter.target_capacity = 256
    adapter.host = SimpleNamespace(
        Error=RequestError,
        required=lambda request, key: request[key],
        timed=lambda call: (call(), 0),
        invocation=lambda result, elapsed: result,
    )
    adapter.spec = SimpleNamespace(device="cpu")
    adapter.tokenizer = MagicMock()
    adapter.model = MagicMock()
    adapter.tokenizer.return_value.to.return_value = {}
    adapter.tokenizer.eos_token_id = 2
    adapter.tokenizer.convert_tokens_to_ids.return_value = 5
    adapter.tokenizer.decode.return_value = "bonjour"
    adapter.model.generate.return_value.__getitem__.return_value.tolist.return_value = [5, 7, 2]
    request = {"source_text": "hello", "target_language": "fra_Latn"}
    for overrides in (
        {"source_text": [1]},
        {"source_language": []},
        {"target_language": {}},
        {"source_language": "invalid"},
        {"target_language": "invalid"},
        {"max_new_tokens": True},
        {"max_new_tokens": "20"},
        {"max_new_tokens": 1.5},
        {"max_new_tokens": 2**31},
        {"max_new_tokens": -(2**31) - 1},
    ):
        with pytest.raises(RequestError):
            adapter.invoke(request | overrides, tmp_path)
    adapter.tokenizer.assert_not_called()
    adapter.model.generate.assert_not_called()
    for limit, expected in ((-1, 128), (20, 20), (2**31 - 1, 256)):
        result = adapter.invoke(request | {"max_new_tokens": limit}, tmp_path)
        assert result == {"output_tokens": 2, "token_ids": [5, 7], "text": "bonjour"}
        assert adapter.model.generate.call_args.kwargs["max_new_tokens"] == expected
