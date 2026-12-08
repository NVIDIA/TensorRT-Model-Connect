# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail explicit --e2e-testcase selections that match no collected E2E case."""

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
    if not requested:
        return
    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if not (name.startswith("test_") and name.endswith("_e2e") and spec is not None):
            continue
        if item.get_closest_marker("skip") is not None:
            continue
        case = spec.params.get("case_name")
        if isinstance(case, str):
            collected.add(case)
        elif isinstance(spec.id, str) and spec.id and spec.id != "NOTSET":
            collected.add(spec.id)
    missing = requested - collected
    if missing:
        raise pytest.UsageError(
            f"E2E testcases match no collected case: {sorted(missing)}"
        )
