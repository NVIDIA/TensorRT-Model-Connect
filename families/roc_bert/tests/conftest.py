# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-local pytest hooks for RoCBert E2E testcase selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FAMILY = "roc_bert"
MANIFEST_DIR = Path(__file__).parent / "manifests"


def _selectors(values, flag_name: str | None = None) -> set[str]:
    parsed: set[str] = set()
    for value in values or []:
        chunk = {item.strip() for item in str(value).split(",") if item.strip()}
        if not chunk and flag_name is not None:
            raise pytest.UsageError(f"{flag_name} contained an empty selector: {value!r}")
        parsed |= chunk
    return parsed


def _models_from_file(models_file: object) -> set[str]:
    if models_file is None:
        return set()
    literal_path = str(models_file)
    if not literal_path.strip():
        raise pytest.UsageError("--e2e-models-file path must not be empty")
    entries = {
        line.strip()
        for line in Path(literal_path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not entries:
        raise pytest.UsageError(f"--e2e-models-file contained no model selectors: {models_file}")
    return entries


def _validate_manifest_selection(models: set[str], cases: set[str]) -> tuple[list[str], bool]:
    manifests = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(MANIFEST_DIR.glob("*.json"))
    ]
    owned = {FAMILY}
    matched = []
    for manifest in manifests:
        case_names = [str(case["name"]) for case in manifest["testcases"]]
        owned |= {str(manifest["name"]), *case_names}
        matched += [
            name
            for name in case_names
            if (not models or name in models or {FAMILY, str(manifest["name"])} & models)
            and (not cases or name in cases)
        ]
    targets_family = bool(models & owned)
    if not matched and targets_family:
        raise pytest.UsageError(
            "The explicit RoCBert model and testcase selection matched no cases"
        )
    return matched, targets_family


def _known_testcases(items) -> set[str]:
    known: set[str] = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        if (name == "test_e2e" or (name.startswith("test_") and name.endswith("_e2e"))) and hasattr(
            item, "callspec"
        ):
            val = item.callspec.params.get("case_name")
            if isinstance(val, str) and val:
                known.add(val)
    return known


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items) -> None:
    """Reject empty --e2e-models-file, disjoint family/case selectors, and deselected E2E runs."""
    models = _selectors(config.getoption("--e2e-model"), "--e2e-model") | _models_from_file(
        config.getoption("--e2e-models-file")
    )
    selected = _selectors(config.getoption("--e2e-testcase"), "--e2e-testcase")
    matched, targets_family = _validate_manifest_selection(models, selected)
    known = _known_testcases(items)
    if targets_family and not (set(matched) <= known):
        raise pytest.UsageError(
            "The explicit RoCBert model selection left deselected or missing E2E testcases"
        )
    if selected:
        unknown = sorted(selected - known)
        if unknown:
            raise pytest.UsageError(f"Unknown E2E testcase(s): {unknown}")
