# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from .selection import model_filters, require_collected_cases, selected_names


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Validate requested cases before CPU/GPU filtering removes items."""
    requested = selected_names(config, "--e2e-testcase")
    if not requested:
        return
    family_e2e = Path(__file__).with_name("test_e2e.py")
    explicit_models = model_filters(config)
    if any(
        item.path == family_e2e
        and (not explicit_models or item.get_closest_marker("skip") is None)
        for item in items
    ):
        require_collected_cases(requested, items)
