# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-local pytest collection guard for explicit E2E model and testcase selection."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config, items) -> None:
    roformer_tests_collected = any(
        "families/roformer/tests" in str(getattr(item, "fspath", "")).replace("\\", "/")
        for item in items
    )
    if not roformer_tests_collected:
        return

    from families.roformer.tests import test_e2e as e2e

    e2e._resolve_selection(config)

    testcase_filters = e2e._parse_selector_list(config.getoption("--e2e-testcase"))
    model_filters = e2e._parsed_model_selectors(config)
    if not testcase_filters or model_filters:
        return

    matched_cases = {
        item.callspec.params.get("case_name")
        for item in items
        if hasattr(item, "callspec") and (item.originalname or "").endswith("e2e")
    }
    matched_cases.discard(None)
    missing = testcase_filters - matched_cases
    if missing:
        raise pytest.UsageError(
            f"E2E selectors matched no collected cases: {sorted(missing)}"
        )
