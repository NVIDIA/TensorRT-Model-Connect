# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject testcase-only selections that match no collected E2E case."""

import pytest


def pytest_collection_finish(session):
    config = session.config
    if config.getoption("--e2e-model") or config.getoption("--e2e-models-file"):
        return
    selected = {
        name.strip()
        for argument in config.getoption("--e2e-testcase") or ()
        for name in argument.split(",")
        if name.strip()
    }
    if not selected:
        return
    collected = {
        item.callspec.params.get("case_name")
        for item in session.items
        if hasattr(item, "callspec")
        and (
            item.name.split("[", 1)[0].endswith("e2e") or item.get_closest_marker("e2e") is not None
        )
    }
    if selected.isdisjoint(collected):
        raise pytest.UsageError(f"no collected E2E testcase matches {sorted(selected)}")
