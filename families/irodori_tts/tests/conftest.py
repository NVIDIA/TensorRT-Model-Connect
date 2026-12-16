# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail explicit --e2e-testcase selections that match no collected Irodori-TTS E2E case."""

from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent


def _is_external_item(item) -> bool:
    path = getattr(item, "path", None)
    return path is not None and Path(str(path)).resolve().parent != _TESTS_DIR


def pytest_deselected(items):
    for item in items:
        if _is_external_item(item):
            item.config._irodori_tts_multi_family = True
            return


@pytest.hookimpl(trylast=True)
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
    # Never interfere with sibling families in multi-family pytest invocations,
    # even when -k/-m deselected all sibling-family items before this hook ran.
    if getattr(config, "_irodori_tts_multi_family", False) or any(
        _is_external_item(item) for item in items
    ):
        return
    collected = set()
    for item in items:
        func_name = (
            getattr(item, "originalname", None) or str(getattr(item, "name", "")).split("[", 1)[0]
        )
        if func_name != "test_independent_reference_e2e":
            continue
        if item.get_closest_marker("skip") is not None:
            continue
        spec = getattr(item, "callspec", None)
        if spec is None:
            continue
        case_name = spec.params.get("case_name")
        if isinstance(case_name, str):
            collected.add(case_name)
    missing = requested - collected
    if missing:
        raise pytest.UsageError(
            f"Irodori-TTS E2E testcases match no collected case: {sorted(missing)}"
        )
