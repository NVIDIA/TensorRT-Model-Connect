# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest hooks for I-BERT E2E selection validation before -k deselection."""

from __future__ import annotations

import pytest


_E2E_PARAM_KEYS = ("case_name", "case", "testcase")


def extract_e2e_names(items) -> set[str]:
    """Collect testcase names from E2E-parametrized items across families, skipping None placeholders."""
    names: set[str] = set()
    for item in items:
        if not (getattr(item, "originalname", "") or "").endswith("e2e"):
            continue
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        if any(key in callspec.params and callspec.params[key] is None for key in _E2E_PARAM_KEYS):
            continue
        if isinstance(callspec.id, str) and callspec.id:
            names.add(callspec.id)
        for key in _E2E_PARAM_KEYS:
            value = callspec.params.get(key)
            if isinstance(value, str) and value:
                names.add(value)
    return names


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, items) -> None:
    """Record collected E2E parameter names before pytest applies -k deselection."""
    session._ibert_collected_e2e_names = extract_e2e_names(items)
