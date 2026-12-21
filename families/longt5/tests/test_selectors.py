# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from .test_e2e import _matching_cases, _uncollected_cases


CORAL = "longt5-sci-simplify-coral"


def test_model_and_case_selectors_intersect():
    assert _matching_cases({"longt5"}, {CORAL}, targeted=False) == [CORAL]


def test_explicit_selection_rejects_a_nonexistent_case():
    selections = [
        ({"longt5"}, {"no-such-case"}, False),
        (set(), {"no-such-case"}, True),
        ({"other-family"}, {CORAL}, False),
        ({CORAL}, {CORAL, "longt5-sci-simplify-urban-trees"}, False),
    ]
    for models, cases, targeted in selections:
        with pytest.raises(pytest.UsageError, match="did not select"):
            _matching_cases(models, cases, targeted=targeted)


def test_other_families_can_own_the_requested_cases():
    assert _matching_cases(set(), {"another-family-case"}, targeted=False) == []


@pytest.mark.parametrize("selector", ["model", "testcase"])
def test_family_selector_typo_fails_even_during_repository_collection(selector):
    typo = {"longt5-sci-simplify-corla"}
    models, cases = (typo, set()) if selector == "model" else (set(), typo)
    with pytest.raises(pytest.UsageError, match=f"unknown LongT5 E2E {selector}"):
        _matching_cases(models, cases, targeted=False)


def test_unrecognized_testcase_only_selection_is_unowned():
    other = SimpleNamespace(
        originalname="test_other_e2e", callspec=SimpleNamespace(params={"case_name": "other-case"})
    )
    sentinel = SimpleNamespace(
        originalname="test_longt5_reference_e2e", callspec=SimpleNamespace(params={"case_name": None})
    )
    assert _uncollected_cases({"sci-simplify-coral"}, [other, sentinel]) == {"sci-simplify-coral"}
    assert _uncollected_cases({"other-case"}, [other, sentinel]) == set()


@pytest.mark.parametrize("case,expected_status", [("sci-simplify-coral", 1), ("other-case", 0)])
def test_testcase_only_ownership_at_collection(tmp_path, case, expected_status):
    model_file = tmp_path / "empty-models.txt"
    model_file.write_text("# No model filter\n", encoding="utf-8")
    other_file = tmp_path / "test_other_case.py"
    other_file.write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('case_name', ['other-case'])\n"
        "def test_placeholder_e2e(case_name):\n"
        "    assert case_name == 'other-case'\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--rootdir", str(root), "families/longt5/tests", str(other_file),
            "--e2e-testcase", case, "--e2e-models-file", str(model_file),
            "-k", "test_longt5_reference_e2e or test_placeholder_e2e",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    if expected_status == 1:
        assert "match no collected case" in result.stdout
    else:
        assert "1 skipped" in result.stdout and "1 passed" in result.stdout
