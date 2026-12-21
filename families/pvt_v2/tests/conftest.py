# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

_E2E_FILE = Path(__file__).with_name("test_e2e.py")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    requested = {
        name for option in config.getoption("--e2e-testcase", default=[]) for name in option.split(",")
    }
    if not requested or not any(item.path == _E2E_FILE for item in items):
        return

    for item in items:
        test_name = getattr(item, "originalname", "") or ""
        call = getattr(item, "callspec", None)
        if call is None or not test_name.startswith("test_") or not test_name.endswith("e2e"):
            continue
        param_name = call.params.get("case_name")
        if isinstance(param_name, str):
            requested.discard(param_name)
        case = call.params.get("case")
        if isinstance(case, dict):
            case = case.get("name")
        if isinstance(case, str):
            requested.discard(case)

    if requested:
        raise pytest.UsageError(f"Unrecognized E2E testcases: {', '.join(sorted(requested))}")
