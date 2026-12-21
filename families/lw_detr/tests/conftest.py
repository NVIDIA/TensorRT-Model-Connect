# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from .selection import selection

_TEST_ROOT = Path(__file__).resolve().parent
_MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((_TEST_ROOT / "manifests").glob("*.json"))
]
_FAMILY = "lw_detr"
_CASE_NAMES = {case["name"] for manifest in _MANIFESTS for case in manifest["testcases"]}
_OWN_NAMES = {_FAMILY} | {manifest["name"] for manifest in _MANIFESTS} | _CASE_NAMES


def _is_own_item(item) -> bool:
    path = getattr(item, "path", None) or getattr(item, "fspath", None)
    if path is None:
        return True
    try:
        return Path(str(path)).resolve().is_relative_to(_TEST_ROOT)
    except OSError:
        return False


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Validate explicit LW-DETR selectors without altering other families' collection."""
    models, requested = selection(config)
    if models and requested and (_OWN_NAMES & models) and not (_CASE_NAMES & requested):
        raise pytest.UsageError(
            f"Selection for {_FAMILY} must include a testcase of {sorted(_CASE_NAMES)}"
        )
    if models or not requested:
        return
    if any(not _is_own_item(item) for item in items):
        return

    collected = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        spec = getattr(item, "callspec", None)
        if not (name.startswith("test_") and name.endswith("e2e") and spec):
            continue
        if any(
            repr(value) == "<NOTSET>" or type(value).__name__ == "NotSetType"
            for value in spec.params.values()
        ):
            continue
        case = spec.params.get("case_name")
        if isinstance(case, str):
            collected.add(case)
    if missing := requested - collected:
        raise pytest.UsageError(f"Unknown LW-DETR E2E testcase selection: {sorted(missing)}")
