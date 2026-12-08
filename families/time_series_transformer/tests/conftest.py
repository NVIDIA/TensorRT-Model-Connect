# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from .selection import model_filters, require_collected_cases, selected_names


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Validate testcase-only requests before CPU/GPU filtering removes items."""
    requested = selected_names(config, "--e2e-testcase")
    if not requested or model_filters(config):
        return
    family_e2e = Path(__file__).with_name("test_e2e.py")
    if any(item.path == family_e2e for item in items):
        require_collected_cases(requested, items)
