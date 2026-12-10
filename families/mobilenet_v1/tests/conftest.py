# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Reject mistyped E2E selectors while allowing other collected families."""
    requested_cases = {
        name
        for value in config.getoption("--e2e-testcase") or []
        for part in value.split(",")
        if (name := part.strip())
    }
    requested_models = {
        name
        for value in config.getoption("--e2e-model") or []
        for part in value.split(",")
        if (name := part.strip())
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        requested_models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    own_test = Path(__file__).with_name("test_e2e.py")
    if not (requested_cases or requested_models) or not any(
        item.path == own_test for item in items
    ):
        return

    collected = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        get_marker = getattr(item, "get_closest_marker", None)
        if callable(get_marker) and get_marker("skip") is not None:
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
        elif item.path != own_test:
            collected.add(spec.id)

    missing = sorted(requested_cases - collected)
    if missing:
        raise pytest.UsageError(
            f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}"
        )
    if requested_models and not collected:
        raise pytest.UsageError(
            f"--e2e-model matches no E2E case of this session: {', '.join(sorted(requested_models))}"
        )
