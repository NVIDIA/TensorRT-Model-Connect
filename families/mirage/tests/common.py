# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Case selection, checkpoint and runtime lookup for Mirage tests."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

FAMILY = "mirage"
ELSEWHERE = "__other_family_selected__"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
CHECKPOINT_FILES = ("config.json", "mirage.cact")


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _filters(config, option: str) -> set[str]:
    values = set()
    for raw in config.getoption(option) or []:
        values.update(item.strip() for item in str(raw).split(",") if item.strip())
    return values


def selected_cases(config) -> tuple[list[str], bool]:
    model_filters = _filters(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = _filters(config, "--e2e-testcase")
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    family_tokens = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
    family_named = bool(model_filters.intersection(family_tokens))
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    if selected:
        return sorted(selected), True
    if family_named:
        raise pytest.UsageError(
            f"{FAMILY} E2E selectors matched no case "
            f"(models={sorted(model_filters)}, testcases={sorted(testcase_filters)})"
        )
    if testcase_filters and not model_filters:
        return [ELSEWHERE], True
    return [], True


def parametrize_cases(metafunc, fixture: str, keep=lambda manifest: True) -> None:
    names, enabled = selected_cases(metafunc.config)
    names = [name for name in names if name == ELSEWHERE or keep(CASES[name][1])]
    parameters = (
        names
        if enabled
        else [
            pytest.param(
                name,
                marks=pytest.mark.skip(
                    reason="direct E2E requires one of the three explicit E2E selectors"
                ),
            )
            for name in names
        ]
    )
    metafunc.parametrize(fixture, parameters, ids=names)


def require_known_case(case_name: str, request) -> None:
    requested = _filters(request.config, "--e2e-testcase")
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and re.fullmatch(r"test_.*e2e", item.originalname or "")
        } - {ELSEWHERE}
        missing = requested - collected
        if missing:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


def required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def model_dir(hf_id: str, revision: str | None) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=hf_id,
            revision=revision,
            allow_patterns=list(CHECKPOINT_FILES),
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {hf_id}"
        ) from error
    return Path(snapshot)


def asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path
