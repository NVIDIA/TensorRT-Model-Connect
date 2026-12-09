# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if config.getoption("--e2e-model") or config.getoption("--e2e-models-file"):
        return
    requested = {
        name.strip()
        for group in config.getoption("--e2e-testcase") or ()
        for name in str(group).split(",")
        if name.strip()
    }
    # Mixed-family runs can use selectors with their own parameter names.
    if not requested or any(not item.path.is_relative_to(Path(__file__).parent) for item in items):
        return
    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if name.startswith("test_") and name.endswith("_e2e") and spec is not None:
            case = spec.params.get("case_name")
            if isinstance(case, str):
                collected.add(case)
    if requested - collected:
        raise pytest.UsageError(
            f"E2E testcases match no collected case: {sorted(requested - collected)}"
        )
