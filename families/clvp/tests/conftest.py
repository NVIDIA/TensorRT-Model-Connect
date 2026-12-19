# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from .selection import selectors


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    models, requested = selectors(config)
    if models or not requested:
        return
    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if name.startswith("test_") and name.endswith("e2e") and spec:
            case = spec.params.get("case_name", spec.id)
            if isinstance(case, str):
                collected.add(case)
    if missing := requested - collected:
        raise pytest.UsageError(f"Unknown collected E2E testcase selection: {sorted(missing)}")
