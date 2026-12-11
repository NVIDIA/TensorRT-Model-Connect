# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

_E2E = Path(__file__).with_name("test_e2e.py")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    requested = {
        name.strip()
        for group in config.getoption("--e2e-testcase")
        for name in group.split(",")
        if name.strip()
    }
    if not requested or not any(item.path == _E2E for item in items):
        return

    for item in items:
        name = getattr(item, "originalname", "") or ""
        call = getattr(item, "callspec", None)
        if call is None or not (name.startswith("test_") and name.endswith("e2e")):
            continue
        case_name = call.params.get("case_name")
        if isinstance(case_name, str):
            requested.discard(case_name)
        case = call.params.get("case")
        if isinstance(case, dict):
            case = case.get("name")
        if isinstance(case, str):
            requested.discard(case)

    if requested:
        raise pytest.UsageError(f"Unrecognized E2E testcases: {', '.join(sorted(requested))}")
