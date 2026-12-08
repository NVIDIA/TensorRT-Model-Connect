# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fail-closed E2E case selection in families/neomme/tests/test_e2e.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import families.neomme.tests.test_e2e as e2e_mod
from families.neomme.tests.test_e2e import (
    CASES,
    _UNMATCHED,
    _has_other_runnable_e2e,
    _select_case_names,
)


def _fake_config(models=None, cases=None, models_file=None):
    mapping = {
        "--e2e-model": models or [],
        "--e2e-testcase": cases or [],
        "--e2e-models-file": models_file,
    }
    return SimpleNamespace(getoption=lambda name, default=None: mapping.get(name, default))


def test_select_by_family_and_case() -> None:
    cfg = _fake_config(models=["neomme"], cases=["neomme-260m-bf16-image"])
    enabled, selected = _select_case_names(cfg, env={})
    assert enabled is True
    assert selected == ["neomme-260m-bf16-image"]


def test_disjoint_family_and_case_emits_unmatched_sentinel() -> None:
    cfg = _fake_config(models=["neomme-260m-fp16"], cases=["neomme-260m-bf16-image"])
    enabled, selected = _select_case_names(cfg, env={})
    assert enabled is True
    assert selected == [_UNMATCHED]


def test_sibling_selection_detected_without_failing_neomme() -> None:
    sibling_item = SimpleNamespace(
        originalname="test_other_e2e",
        name="test_other_e2e",
        nodeid="families/other_family/tests/test_e2e.py::test_other_e2e",
        get_closest_marker=lambda m: True if m == "e2e" else None,
        path="/repo/families/other_family/tests/test_e2e.py",
    )
    assert _has_other_runnable_e2e([sibling_item], {"other_family"}, set()) is True
    assert _has_other_runnable_e2e([sibling_item], {"families"}, set()) is False
    assert _has_other_runnable_e2e([sibling_item], {"tests"}, set()) is False
    assert _has_other_runnable_e2e([sibling_item], {"other_fam"}, set()) is False
    assert _has_other_runnable_e2e([sibling_item], set(), {"other_fam"}) is False
    assert _has_other_runnable_e2e([sibling_item], {"other_family"}, {"unmatched_case"}) is False
    assert _has_other_runnable_e2e([sibling_item], {"neomme"}, set()) is False
    assert _has_other_runnable_e2e([sibling_item], {"bogus_model"}, set()) is False
    assert len(CASES) == 5

    # Explicit --e2e-model neomme with a sibling --e2e-testcase must fail closed rather than skip.
    req = SimpleNamespace(
        config=_fake_config(models=["neomme"], cases=["other-family-case"]),
        session=SimpleNamespace(items=[sibling_item]),
    )
    with pytest.raises(pytest.UsageError):
        e2e_mod.test_e2e(_UNMATCHED, req, None, SimpleNamespace())

    # Unmatched --e2e-model bogus_model must also fail even when another module defines pytest_generate_tests.
    bogus_req = SimpleNamespace(
        config=_fake_config(models=["bogus_model"], cases=[]),
        session=SimpleNamespace(items=[sibling_item]),
    )
    with pytest.raises(pytest.UsageError):
        e2e_mod.test_e2e(_UNMATCHED, bogus_req, None, SimpleNamespace())


def test_empty_models_file_raises_usage_error(tmp_path) -> None:
    empty_file = tmp_path / "empty_models.txt"
    empty_file.write_text("# comment only\n\n", encoding="utf-8")
    cfg = _fake_config(models_file=str(empty_file))
    with pytest.raises(pytest.UsageError, match="contains no model selectors"):
        _select_case_names(cfg, env={})

    comma_only = _fake_config(models=[","])
    with pytest.raises(pytest.UsageError, match="no usable selector"):
        _select_case_names(comma_only, env={})
