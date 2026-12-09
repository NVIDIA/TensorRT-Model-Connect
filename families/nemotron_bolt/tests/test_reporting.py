# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.nemotron_bolt.tests import test_e2e as e2e
from tools.e2e_report import _demo_output


@pytest.mark.parametrize("case_name,wrong", [
    ("nemotron-bolt-74b-primes", False),
    ("nemotron-bolt-74b-media", False),
    ("nemotron-bolt-74b-media", True),
])
def test_answer_preview_uses_ordered_native_answers(case_name, wrong, monkeypatch):
    manifest = json.loads(next(e2e._MANIFEST_DIR.glob("*.json")).read_text())
    requests = next(case["requests"] for case in manifest["testcases"] if case["name"] == case_name)
    actual = [{"id": r["id"], "text": r["expected"].upper(), "token_ids": [7]} for r in requests]
    if wrong:
        actual[-1]["text"] = "observed wrong answer"
    saved = {}
    monkeypatch.setattr(e2e, "record_evidence", saved.__setitem__)
    if wrong:
        with pytest.raises(AssertionError, match="observed wrong answer"):
            e2e._check_answers(requests, actual)
    else:
        e2e._check_answers(requests, actual)
    assert saved["native"]["answers"] == actual
    text = "\n".join(f"{item['id']}: {item['text']}" for item in actual)
    assert f'<p class="readable">{text}</p>' in _demo_output(
        saved["native"], role="native", task=manifest["task"],
    )
