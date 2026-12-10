# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest


def selection(config):
    def values(flag):
        return {
            value.strip()
            for raw in config.getoption(flag) or ()
            for value in str(raw).split(",")
            if value.strip()
        }

    models = values("--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip() for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, values("--e2e-testcase")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Reject nonexistent testcase-only selections before marker deselection."""
    models, cases = selection(config)
    if models or not cases:
        return
    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if name.startswith("test_") and name.endswith("e2e") and spec is not None:
            case = spec.params.get("case_name", spec.id)
            if isinstance(case, str):
                collected.add(case)
    if missing := cases - collected:
        raise pytest.UsageError(f"Unknown collected E2E testcase selection: {sorted(missing)}")
