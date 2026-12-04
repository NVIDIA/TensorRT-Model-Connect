# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every nightly waive names one family manifest testcase and the issue that tracks it."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WAIVE_LIST = ROOT / "tools/nightly_waive_list.json"
FIELDS = {"family", "testcase", "issue", "reason"}
ISSUE = re.compile(r"https://github\.com/NVIDIA/TensorRT-Model-Connect/issues/[1-9][0-9]*")


def _manifest_cases(family: str) -> set[str]:
    return {
        str(case["name"])
        for manifest in (ROOT / "families" / family / "tests/manifests").glob("*.json")
        for case in json.loads(manifest.read_text(encoding="utf-8"))["testcases"]
    }


def test_nightly_waives_name_manifest_cases_and_their_issues() -> None:
    data = json.loads(WAIVE_LIST.read_text(encoding="utf-8"))
    assert set(data) == {"schema_version", "waives"}
    assert data["schema_version"] == 1
    keys = []
    for waive in data["waives"]:
        assert set(waive) == FIELDS, waive
        assert all(
            isinstance(value, str) and value and value.strip() == value for value in waive.values()
        ), waive
        assert ISSUE.fullmatch(waive["issue"]), waive
        assert waive["testcase"] in _manifest_cases(waive["family"]), waive
        keys.append((waive["family"], waive["testcase"]))
    assert len(keys) == len(set(keys)), keys
