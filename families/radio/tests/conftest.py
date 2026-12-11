# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report misspelled testcase selectors before an E2E test can skip."""

import re

import pytest


_CASE_NAME = re.compile(r"test_.*e2e\[(.+)\]\Z")


def pytest_collection_modifyitems(config, items):
    requested = {
        part.strip()
        for value in config.getoption("--e2e-testcase") or []
        for part in str(value).split(",")
        if part.strip()
    }
    if not requested:
        return
    collected = {match[1] for item in items if (match := _CASE_NAME.fullmatch(item.name))}
    if missing := sorted(requested - collected):
        raise pytest.UsageError(f"No collected E2E testcase matches: {', '.join(missing)}")
