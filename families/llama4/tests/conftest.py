# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pytest collection hooks for the llama4 test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    """Validate --e2e-testcase before -k/-m deselection using standard pytest item IDs."""
    cases = _selection(config, "--e2e-testcase")
    models = _selection(config, "--e2e-model")
    if not cases or models:
        return
    known_ids = set(_LLAMA4_CASES)
    for item in items:
        if (
            item.originalname.startswith("test_")
            and "e2e" in item.originalname
            and hasattr(item, "callspec")
            and item.callspec.id
            and item.callspec.id != "NOTSET"
        ):
            known_ids.add(item.callspec.id)
    missing = cases - known_ids
    if missing:
        raise pytest.UsageError(f"Unknown --e2e-testcase selection: {sorted(missing)}")
