# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .common import CASES, parametrize_cases


@pytest.mark.parametrize("model", ["nougat", "nougat-base", next(iter(CASES))])
def test_wrong_case_for_explicit_nougat_selector_is_an_error(model):
    options = {"--e2e-model": [model], "--e2e-testcase": ["typo"]}
    fixture = SimpleNamespace(config=SimpleNamespace(getoption=options.get))
    with pytest.raises(pytest.UsageError, match="no nougat testcase"):
        parametrize_cases(fixture, "case_name")


def test_models_file_counts_as_selection(tmp_path):
    path = tmp_path / "models.txt"
    path.write_text("nougat-base\n")
    options = {"--e2e-models-file": str(path), "--e2e-testcase": ["typo"]}
    fixture = SimpleNamespace(config=SimpleNamespace(getoption=options.get))
    with pytest.raises(pytest.UsageError, match="no nougat testcase"):
        parametrize_cases(fixture, "case_name")


@pytest.mark.parametrize("case", ["missing", "other-family-case"])
def test_testcase_only_selection_is_resolved_against_collected_items(case):
    from .common import require_selected_case

    config = SimpleNamespace(getoption={"--e2e-testcase": [case]}.get)
    collected = SimpleNamespace(
        callspec=SimpleNamespace(params={"case_name": "other-family-case"}),
        originalname="test_e2e",
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[collected]))
    outcome = pytest.skip.Exception if case == "other-family-case" else pytest.fail.Exception
    with pytest.raises(outcome):
        require_selected_case(request, None)
