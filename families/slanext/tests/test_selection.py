# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.slanext.tests.test_e2e import _selection_decision

INVENTORY = "slanext-wired-inventory"
SCHEDULE = "slanext-wired-schedule"
COLLECTED = {
    INVENTORY: {"slanext"},
    SCHEDULE: {"slanext"},
    "external-case": {"external-family"},
    "unrelated-case": {"unrelated-family"},
}


@pytest.mark.parametrize("models", [set(), {"slanext"}])
def test_selected_family_fails_when_a_requested_case_is_missing(models):
    with pytest.raises(ValueError, match="unknown-case"):
        _selection_decision(models, {"unknown-case"}, INVENTORY, COLLECTED, False)


def test_selection_respects_scope_and_other_families():
    assert _selection_decision({"slanext"}, {INVENTORY}, INVENTORY, COLLECTED, False)
    assert not _selection_decision({"slanext"}, {SCHEDULE}, INVENTORY, COLLECTED, False)
    assert not _selection_decision(set(), {"external-case"}, INVENTORY, COLLECTED, False)
    with pytest.raises(ValueError, match="external-case"):
        _selection_decision({"slanext"}, {"external-case"}, INVENTORY, COLLECTED, False)


def test_conflicting_explicit_case_selectors_fail():
    with pytest.raises(ValueError, match=SCHEDULE):
        _selection_decision({INVENTORY}, {SCHEDULE}, INVENTORY, COLLECTED, False)


def test_selects_slanext_alongside_another_family():
    models = {"slanext", "external-family"}
    assert _selection_decision(models, {INVENTORY, "external-case"}, INVENTORY, COLLECTED, False)
    assert not _selection_decision(models, {"external-case"}, INVENTORY, COLLECTED, False)


@pytest.mark.parametrize(
    "case_params", [{"case_name": "external-case"}, {"case": {"name": "external-case"}}]
)
def test_selection_counts_unmarked_e2e_case_names_only(monkeypatch, tmp_path, case_params):
    from pathlib import Path
    from types import SimpleNamespace

    from families.slanext.tests.test_e2e import _selected

    monkeypatch.delenv("TRTMC_E2E", raising=False)
    tests = tmp_path / "external-family" / "tests"

    def forbid_manifest_read(self, pattern):
        raise AssertionError(f"Unexpected sibling file access: {self / pattern}")

    monkeypatch.setattr(Path, "glob", forbid_manifest_read)
    item = SimpleNamespace(
        path=tests / "test_e2e.py",
        callspec=SimpleNamespace(
            id="external-case-fp16",
            params={**case_params, "precision": "fp16", "manifest": {"hf_id": "org/model"}},
        ),
        get_closest_marker=lambda _: None,
    )
    selectors = {"--e2e-testcase": ["external-case"]}
    request = SimpleNamespace(
        config=SimpleNamespace(
            getoption=lambda option, default=None: selectors.get(option, default)
        ),
        session=SimpleNamespace(items=[item]),
    )
    assert not _selected(request, INVENTORY)
    selectors["--e2e-model"] = ["slanext,org/model"]
    assert not _selected(request, INVENTORY)

    unrelated_item = SimpleNamespace(
        path=tmp_path / "unrelated-family" / "tests" / "test_e2e.py",
        callspec=SimpleNamespace(params={"case_name": "unrelated-case"}),
    )
    request.session.items.append(unrelated_item)
    selectors["--e2e-testcase"] = ["unrelated-case"]
    with pytest.raises(ValueError, match="unrelated-case"):
        _selected(request, INVENTORY)
    request.session.items.pop()

    selectors["--e2e-testcase"] = ["fp16"]
    item.get_closest_marker = lambda _: object()
    with pytest.raises(ValueError, match="fp16"):
        _selected(request, INVENTORY)


def test_unselected_family_does_not_mask_empty_model_case_intersection():
    with pytest.raises(ValueError, match="external-case"):
        _selection_decision(
            {"slanext", "unrelated-family"}, {"external-case"}, INVENTORY, COLLECTED, False
        )


def test_selected_model_cannot_silently_drop_a_second_requested_case():
    with pytest.raises(ValueError, match="external-case"):
        _selection_decision({"slanext"}, {INVENTORY, "external-case"}, INVENTORY, COLLECTED, False)
