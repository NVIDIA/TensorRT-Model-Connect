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
    sibling_runnable = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[multilingual-e5-small-sts]",
        nodeid="families/bert/tests/test_e2e.py::test_e2e[multilingual-e5-small-sts]",
        callspec=SimpleNamespace(params={"case_name": "multilingual-e5-small-sts"}),
        get_closest_marker=lambda m: True if m == "e2e" else None,
        path="/repo/families/bert/tests/test_e2e.py",
    )
    sibling_skipped = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[multilingual-e5-small-sts]",
        nodeid="families/bert/tests/test_e2e.py::test_e2e[multilingual-e5-small-sts]",
        callspec=SimpleNamespace(params={"case_name": "multilingual-e5-small-sts"}),
        get_closest_marker=lambda m: True if m in ("e2e", "skip") else None,
        path="/repo/families/bert/tests/test_e2e.py",
    )
    sibling_unmatched = SimpleNamespace(
        originalname="test_e2e",
        name="test_e2e[unmatched-selector]",
        nodeid="families/bert/tests/test_e2e.py::test_e2e[unmatched-selector]",
        get_closest_marker=lambda m: True if m == "e2e" else None,
        path="/repo/families/bert/tests/test_e2e.py",
    )
    assert _has_other_runnable_e2e([sibling_runnable]) is True
    assert _has_other_runnable_e2e([sibling_runnable], {"multilingual-e5-small-sts"}) is True
    assert _has_other_runnable_e2e([sibling_runnable], {"typo-case-name"}) is False
    assert _has_other_runnable_e2e([sibling_skipped, sibling_unmatched]) is False
    assert len(CASES) == 5

    # Sibling manifest-name selector (--e2e-model multilingual-e5-small) skips cleanly when Bert has a runnable item.
    bert_req = SimpleNamespace(
        config=_fake_config(models=["multilingual-e5-small"], cases=[]),
        session=SimpleNamespace(items=[sibling_runnable]),
    )
    with pytest.raises(pytest.skip.Exception):
        e2e_mod.test_e2e(_UNMATCHED, bert_req, None, SimpleNamespace())

    # Explicit --e2e-model neomme with a sibling --e2e-testcase must fail closed rather than skip.
    req = SimpleNamespace(
        config=_fake_config(models=["neomme"], cases=["other-family-case"]),
        session=SimpleNamespace(items=[sibling_runnable]),
    )
    with pytest.raises(pytest.UsageError):
        e2e_mod.test_e2e(_UNMATCHED, req, None, SimpleNamespace())

    # Unmatched --e2e-model bogus_model (no runnable sibling item) must fail closed.
    bogus_req = SimpleNamespace(
        config=_fake_config(models=["bogus_model"], cases=[]),
        session=SimpleNamespace(items=[sibling_skipped, sibling_unmatched]),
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
