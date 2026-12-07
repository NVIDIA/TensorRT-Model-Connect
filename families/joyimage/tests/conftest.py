# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require testcase-only selections to collect a real E2E case."""

import pytest


def pytest_collection_modifyitems(config, items):
    if config.getoption("--e2e-model", default=[]) or config.getoption(
        "--e2e-models-file", default=None
    ):
        return
    requested = {
        case.strip()
        for raw in config.getoption("--e2e-testcase", default=[]) or []
        for case in raw.split(",")
        if case.strip()
    }
    if not requested:
        return
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if not (name.startswith("test_") and name.endswith("e2e") and spec):
            continue
        case_name = spec.params.get("case_name")
        if spec.id in requested or (isinstance(case_name, str) and case_name in requested):
            return
    raise pytest.UsageError(f"no E2E cases match {sorted(requested)}")
