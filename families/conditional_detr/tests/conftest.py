# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from .selection import selection


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Validate testcase-only selectors before marker deselection."""
    models, requested = selection(config)
    if models or not requested:
        return

    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if not (name.startswith("test_") and name.endswith("e2e") and spec):
            continue
        if any(
            repr(value) == "<NOTSET>" or type(value).__name__ == "NotSetType"
            for value in spec.params.values()
        ):
            continue
        case = spec.params.get("case_name")
        if isinstance(case, str):
            collected.add(case)
        elif "case_name" not in spec.params and spec.id:
            collected.add(spec.id)
    if missing := requested - collected:
        raise pytest.UsageError(f"Unknown collected E2E testcase selection: {sorted(missing)}")
