# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection checks for explicit Stable Audio case selectors."""

from types import SimpleNamespace

import pytest

from families.stable_audio.tests.test_e2e import TEST_ROOT, _selected_cases


@pytest.mark.parametrize("models,testcases,args", [
    (["stable_audio"], ["missing"], ["families"]),
    ([], ["missing"], [str(TEST_ROOT / "test_e2e.py")]),
])
def test_invalid_family_selection_fails_collection(models, testcases, args) -> None:
    options = {"--e2e-model": models, "--e2e-models-file": None, "--e2e-testcase": testcases}
    config = SimpleNamespace(getoption=options.__getitem__, args=args)
    with pytest.raises(pytest.UsageError, match="no Stable Audio testcase"):
        _selected_cases(config)


def test_testcase_for_another_family_remains_unselected() -> None:
    options = {"--e2e-model": [], "--e2e-models-file": None, "--e2e-testcase": ["another-family-case"]}
    config = SimpleNamespace(getoption=options.__getitem__, args=["families"])
    assert _selected_cases(config) == ([], True)
