# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-local pytest hooks for ERNIE E2E testcase selection."""

from __future__ import annotations

import pytest


def _selectors(values) -> set[str]:
    return {
        item.strip()
        for value in values or []
        for item in str(value).split(",")
        if item.strip()
    }


def _known_testcases(items) -> set[str]:
    known: set[str] = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        if name.startswith("test_") and name.endswith("e2e") and hasattr(item, "callspec"):
            case = item.callspec.params.get("case_name")
            if isinstance(case, str) and case:
                known.add(case)
    return known


def pytest_collection_modifyitems(config, items) -> None:
    """Reject unknown --e2e-testcase selections even when GPU tests are deselected."""
    selected = _selectors(config.getoption("--e2e-testcase"))
    if (
        selected
        and not _selectors(config.getoption("--e2e-model"))
        and not config.getoption("--e2e-models-file")
    ):
        known = _known_testcases(items)
        unknown = sorted(selected - known)
        if unknown:
            raise pytest.UsageError(f"Unknown E2E testcase(s): {unknown}")
