# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Reject mistyped selectors while allowing cases from other collected families."""
    requested = {
        name
        for value in config.getoption("--e2e-testcase")
        for part in value.split(",")
        if (name := part.strip())
    }
    own_test = Path(__file__).with_name("test_e2e.py")
    if not requested or not any(item.path == own_test for item in items):
        return

    collected = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        case = params.get("case_name")
        if isinstance(case, str):
            collected.add(case)

    missing = sorted(requested - collected)
    if missing:
        raise pytest.UsageError(
            f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}"
        )
