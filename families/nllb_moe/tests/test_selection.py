# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.nllb_moe.tests.test_e2e import _selected


@pytest.mark.parametrize(
    ("model", "case"),
    [
        ("nllb_moe", "other"),
        ("nllb-moe-54b", "nllb-moe-54b-profile-max"),
    ],
)
def test_conflicting_selectors_fail_after_selecting_this_family(model, case):
    options = {"--e2e-model": [model], "--e2e-testcase": [case]}
    with pytest.raises(pytest.UsageError, match="do not select a case"):
        _selected(SimpleNamespace(getoption=options.get), "nllb-moe-54b")


def test_own_case_and_unrelated_case_select_independently():
    own = {"--e2e-testcase": ["nllb-moe-54b"]}
    foreign = {"--e2e-testcase": ["other"]}
    assert _selected(SimpleNamespace(getoption=own.get), "nllb-moe-54b")
    other = SimpleNamespace(
        originalname="test_other_e2e", callspec=SimpleNamespace(params={"case_name": "other"})
    )
    assert not _selected(SimpleNamespace(getoption=foreign.get), "nllb-moe-54b", [other])
    with pytest.raises(pytest.UsageError, match="Uncollected E2E testcases"):
        _selected(SimpleNamespace(getoption=foreign.get), "nllb-moe-54b")
