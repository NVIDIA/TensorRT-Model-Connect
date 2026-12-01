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
    own_selected = False
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        spec = getattr(item, "callspec", None)
        if spec is None or any(
            type(value).__name__ == "NotSetType" or repr(value) == "<NOTSET>"
            for value in spec.params.values()
        ):
            continue
        case = spec.params.get("case_name")
        if isinstance(case, str):
            collected.add(case)
            own_selected |= item.path == own_test
        elif item.path != own_test:
            collected.add(spec.id)

    # A selector for another model leaves only a placeholder in this family.
    if not own_selected and (
        config.getoption("--e2e-model") or config.getoption("--e2e-models-file")
    ):
        return
    missing = sorted(requested - collected)
    if missing:
        raise pytest.UsageError(
            f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}"
        )
