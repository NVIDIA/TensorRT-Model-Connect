# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check explicit E2E selectors against the collected session."""

import re
from pathlib import Path

import pytest


def requested_testcases(config: pytest.Config) -> set[str]:
    return {
        item.strip()
        for raw in config.getoption("--e2e-testcase") or []
        for item in str(raw).split(",")
        if item.strip()
    }


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    requested = requested_testcases(config)
    if not requested:
        return
    entrypoint = Path(__file__).with_name("test_e2e.py")
    e2e_items = [
        item for item in items
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
    ]
    if not any(item.path == entrypoint for item in e2e_items):
        return
    collected = set()
    for item in e2e_items:
        callspec = getattr(item, "callspec", None)
        name = callspec.params.get("case_name") if callspec else None
        if isinstance(name, str):
            collected.add(name)
    missing = requested - collected
    if missing:
        raise pytest.UsageError(
            f"No collected E2E case matches --e2e-testcase {', '.join(sorted(missing))}"
        )
