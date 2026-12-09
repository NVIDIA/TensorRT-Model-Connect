# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pytest collection hooks for the llama4 test suite."""

from __future__ import annotations

import pytest


def _selection(config: pytest.Config, name: str) -> set[str]:
    return {
        item.strip()
        for option in (config.getoption(name) or [])
        for item in option.split(",")
        if item.strip()
    }


def pytest_collection_finish(session: pytest.Session) -> None:
    cases = _selection(session.config, "--e2e-testcase")
    models = _selection(session.config, "--e2e-model")
    if not cases or models:
        return
    collected_cases: set[str] = set()
    for item in session.items:
        if not (
            item.originalname.startswith("test_")
            and "e2e" in item.originalname
            and hasattr(item, "callspec")
        ):
            continue
        params = item.callspec.params
        if "case_name" in params:
            collected_cases.add(str(params["case_name"]))
        elif isinstance(params.get("case"), dict) and "name" in params["case"]:
            collected_cases.add(str(params["case"]["name"]))
    missing = cases - collected_cases
    if missing:
        raise pytest.UsageError(f"Unknown --e2e-testcase selection: {sorted(missing)}")
