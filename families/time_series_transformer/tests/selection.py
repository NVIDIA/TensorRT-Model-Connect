# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest


def selected_names(config, option):
    return {
        name.strip()
        for value in config.getoption(option)
        for name in value.split(",")
        if name.strip()
    }


def model_filters(config):
    models = selected_names(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models


def require_collected_cases(requested, items):
    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if not (name.startswith("test_") and "e2e" in name and spec is not None):
            continue
        if item.get_closest_marker("skip") is not None:
            continue
        case = spec.params.get("case_name", spec.id)
        if isinstance(case, str) and case:
            collected.add(case)
    if missing := requested - collected:
        raise pytest.UsageError(f"requested E2E cases not collected: {sorted(missing)}")
