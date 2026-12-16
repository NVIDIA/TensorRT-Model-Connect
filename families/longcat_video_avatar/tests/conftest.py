# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest hooks for longcat_video_avatar E2E testcase selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

_FAMILY = "longcat_video_avatar"
_TEST_ROOT = Path(__file__).resolve().parent
_E2E_FILE = _TEST_ROOT / "test_e2e.py"
_MANIFEST_ROOT = _TEST_ROOT / "manifests"


def _manifest_cases() -> tuple[dict[str, str], frozenset[str]]:
    case_to_model: dict[str, str] = {}
    own_names: set[str] = {_FAMILY}
    for path in sorted(_MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        model_name = str(manifest["name"])
        own_names.add(model_name)
        for case in manifest["testcases"]:
            case_name = str(case["name"])
            case_to_model[case_name] = model_name
            own_names.add(case_name)
    return case_to_model, frozenset(own_names)


def _split_filter(values: list[str]) -> set[str]:
    result: set[str] = set()
    for raw in values:
        for item in raw.split(","):
            item = item.strip()
            if item:
                result.add(item)
    return result


def _model_filters(config: pytest.Config) -> set[str]:
    filters = _split_filter(list(config.getoption("--e2e-model") or []))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return filters


def _is_under_root(path: object, root: Path) -> bool:
    if not isinstance(path, Path):
        return False
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    model_filters = _model_filters(config)
    testcase_filters = _split_filter(list(config.getoption("--e2e-testcase") or []))
    if not model_filters and not testcase_filters:
        return

    # Keep all manifest validation strictly family-local: if any collected item belongs to another
    # family or directory, defer session-wide testcase accounting to the central runner.
    if any(not _is_under_root(getattr(item, "path", None), _TEST_ROOT) for item in items):
        return

    case_to_model, own_names = _manifest_cases()
    # Validate explicit LongCat-only model + testcase intersection even in host-only runs where
    # test_e2e.py was not collected; mixed multi-family --e2e-model selections defer to pytest.
    if model_filters and model_filters.issubset(own_names):
        matched = [
            cname
            for cname, mname in case_to_model.items()
            if (_FAMILY in model_filters or cname in model_filters or mname in model_filters)
            and (not testcase_filters or cname in testcase_filters)
        ]
        if not matched:
            raise pytest.UsageError(
                f"the {_FAMILY} E2E selection matches no testcase: "
                f"--e2e-model {sorted(model_filters)}, --e2e-testcase {sorted(testcase_filters)}"
            )

    if not testcase_filters or (model_filters and not model_filters.issubset(own_names)):
        return

    missing = testcase_filters - set(case_to_model)
    if missing:
        raise pytest.UsageError(
            f"--e2e-testcase {sorted(missing)} matched no {_FAMILY} E2E testcase"
        )
