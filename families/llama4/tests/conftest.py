# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pytest collection hooks for the llama4 test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

_E2E_FILE = Path(__file__).with_name("test_e2e.py")
_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "llama-4-scout-17b-16e-instruct-bf16.json").read_text(
        "utf-8"
    )
)
_LLAMA4_CASES = {case["name"] for case in _MANIFEST["testcases"]}


def _selection(config: pytest.Config, name: str) -> set[str]:
    return {
        item.strip()
        for option in (config.getoption(name) or [])
        for item in option.split(",")
        if item.strip()
    }


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Validate --e2e-testcase before -k/-m deselection against E2E test_e2e items only."""
    cases = _selection(config, "--e2e-testcase")
    models = _selection(config, "--e2e-model")
    if not cases or models or not any(item.path == _E2E_FILE for item in items):
        return
    known_ids = set(_LLAMA4_CASES)
    for item in items:
        if (
            item.path.name == "test_e2e.py"
            and item.originalname == "test_e2e"
            and hasattr(item, "callspec")
            and item.callspec.id
            and item.callspec.id != "NOTSET"
        ):
            known_ids.add(item.callspec.id)
    missing = cases - known_ids
    if missing:
        raise pytest.UsageError(f"Unknown --e2e-testcase selection: {sorted(missing)}")
