# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from .conftest import pytest_collection_modifyitems
from .test_e2e import CASE, _selected_case_names
from .test_e2e import test_e2e as run_e2e


def test_named_family_rejects_unknown_case():
    with pytest.raises(pytest.UsageError, match="matches none"):
        _selected_case_names({"mobilenet_v1"}, {"other-case"})


def test_other_families_are_ignored():
    assert _selected_case_names({"another-family"}, {CASE["name"]}) == []
    assert _selected_case_names(set(), {"other-case"}) == []
    assert _selected_case_names({"mobilenet_v1"}, {CASE["name"]}) == [CASE["name"]]


def test_collection_hook_rejects_typo_and_allows_other_family():
    own_path = Path(__file__).with_name("test_e2e.py")
    other_path = own_path.parent / "other_test_e2e.py"
    own_item = SimpleNamespace(
        path=own_path,
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"case_name": None}, id="other-family-selection"),
    )
    other_item = SimpleNamespace(
        path=other_path,
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"case_name": "other-case"}, id="other-case"),
    )
    sibling_manifest_case = SimpleNamespace(
        path=other_path,
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"manifest": "m", "case": "c"}, id="sibling-case-id"),
    )
    cfg_typo = SimpleNamespace(getoption=lambda opt: ["typo"] if opt == "--e2e-testcase" else [])
    with pytest.raises(pytest.UsageError, match="typo"):
        pytest_collection_modifyitems(cfg_typo, [own_item, other_item])

    cfg_other = SimpleNamespace(
        getoption=lambda opt: ["other-case"] if opt == "--e2e-testcase" else []
    )
    pytest_collection_modifyitems(cfg_other, [own_item, other_item])

    cfg_sibling_id = SimpleNamespace(
        getoption=lambda opt: ["sibling-case-id"] if opt == "--e2e-testcase" else []
    )
    pytest_collection_modifyitems(cfg_sibling_id, [own_item, sibling_manifest_case])

    cfg_bad_model = SimpleNamespace(
        getoption=lambda opt: ["unknown-model"] if opt == "--e2e-model" else None
    )
    with pytest.raises(pytest.UsageError, match="unknown-model"):
        pytest_collection_modifyitems(cfg_bad_model, [own_item])
    pytest_collection_modifyitems(cfg_bad_model, [own_item, other_item])


def test_placeholder_case_skips_cleanly(tmp_path):
    with pytest.raises(pytest.skip.Exception, match="different family"):
        run_e2e(None, tmp_path)
