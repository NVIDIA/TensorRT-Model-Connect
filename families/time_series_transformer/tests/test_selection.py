# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.time_series_transformer.tests.conftest import pytest_collection_modifyitems
from families.time_series_transformer.tests.selection import require_collected_cases
from families.time_series_transformer.tests.test_e2e import MANIFEST, pytest_generate_tests

CASE = MANIFEST["testcases"][0]["name"]


def item(case, *, name="test_e2e", skipped=False, owned=True):
    return SimpleNamespace(
        originalname=name,
        path=Path(__file__).with_name("test_e2e.py" if owned else "other_family_e2e.py"),
        callspec=SimpleNamespace(params={"case_name": case}, id=case),
        get_closest_marker=lambda _name: True if skipped else None,
    )


def test_collected_owner_satisfies_case_selector():
    require_collected_cases({"from-another-family"}, [item("from-another-family")])


def test_unknown_case_fails_before_deselection():
    with pytest.raises(pytest.UsageError, match=r"not collected: \['mistyped'\]"):
        require_collected_cases(
            {"known", "mistyped"},
            [item("known"), item("mistyped", name="test_cpu"), item("mistyped", skipped=True)],
        )


def config(models, cases, models_file=None):
    options = {"--e2e-model": models, "--e2e-testcase": cases, "--e2e-models-file": models_file}
    return SimpleNamespace(getoption=options.__getitem__)


def parameters(models, cases, models_file=None):
    result = []

    def parametrize(arg, values):
        assert arg == "case_name"
        result.extend(
            (param.values[0], tuple(mark.name for mark in param.marks)) for param in values
        )

    pytest_generate_tests(
        SimpleNamespace(
            config=config(models, cases, models_file),
            fixturenames=["case_name"],
            parametrize=parametrize,
        )
    )
    return result


def test_explicit_family_and_unmatched_case_fail():
    with pytest.raises(pytest.UsageError, match="matches both selectors"):
        parameters([MANIFEST["family"]], ["wrong-case"])


def test_another_family_selects_no_own_case():
    assert parameters(["another_family"], [CASE]) == []


def test_models_file_ignores_comments_and_blank_lines(tmp_path):
    models = tmp_path / "models.txt"
    models.write_text(f"# {MANIFEST['family']}\n\n {CASE} \n", encoding="utf-8")
    assert parameters([], [], models) == [(CASE, ())]


def test_explicit_case_is_enabled_and_default_cases_are_skipped():
    assert parameters([], [CASE]) == [(CASE, ())]
    case_names = sorted(case["name"] for case in MANIFEST["testcases"])
    assert parameters([], []) == [(name, ("skip",)) for name in case_names]
    assert parameters([MANIFEST["family"]], []) == [(name, ()) for name in case_names]


def test_collection_rejects_typo_for_current_family():
    with pytest.raises(pytest.UsageError, match="mistyped"):
        pytest_collection_modifyitems(config([], ["mistyped"]), [item(None, skipped=True)])


def test_collection_preserves_other_families_and_explicit_model_filters():
    own_placeholder = item(None, skipped=True)
    other = item("other-case", owned=False)
    pytest_collection_modifyitems(config([], ["other-case"]), [own_placeholder, other])
    pytest_collection_modifyitems(config(["other_family"], ["unknown"]), [own_placeholder])
    pytest_collection_modifyitems(config([], ["unknown"]), [other])


def test_collection_rejects_partial_match_for_explicit_family():
    options = config([MANIFEST["family"]], [CASE, "mistyped"])
    with pytest.raises(pytest.UsageError, match="mistyped"):
        pytest_collection_modifyitems(options, [item(CASE)])
