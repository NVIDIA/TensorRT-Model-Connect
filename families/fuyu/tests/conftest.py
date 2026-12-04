# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject unmatched case selectors before pytest applies GPU marker filters."""

from pathlib import Path
import re

import pytest

from families.fuyu.tests.test_e2e import CASES, FAMILY, MANIFEST, _models, _selection


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    cases = _selection(config, "--e2e-testcase")
    models = _models(config)
    if models:
        if not models.intersection({FAMILY, MANIFEST["name"], *CASES}):
            return
        cases = {case for case in cases if case.startswith("fuyu-8b-")}
    if not cases:
        return
    fuyu_e2e = Path(__file__).with_name("test_e2e.py")
    if not any(item.path == fuyu_e2e for item in items):
        return
    known_cases = {
        item.callspec.params.get("case_name")
        for item in items
        if hasattr(item, "callspec")
        and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
    }
    if unmatched := cases - known_cases:
        raise pytest.UsageError(f"Fuyu E2E selection matched no testcase: {sorted(unmatched)}")
