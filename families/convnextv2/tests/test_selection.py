# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .test_e2e import CASES, _missing_case_names, _selected_case_names

FP32_CASE = "convnextv2-base-22k-384"
FP16_CASE = "convnextv2-base-22k-384-fp16"


def test_named_family_rejects_unknown_case():
    with pytest.raises(pytest.UsageError, match="matches none"):
        _selected_case_names({"convnextv2"}, {"other-case"})


def test_other_families_are_ignored():
    assert _selected_case_names({"another-family"}, {FP32_CASE}) == []
    assert _selected_case_names(set(), {"other-case"}) == []
    assert _selected_case_names({"convnextv2"}, {FP32_CASE}) == [FP32_CASE]
    assert _selected_case_names({FP16_CASE}, set()) == [FP16_CASE]
    assert sorted(_selected_case_names({"convnextv2"}, set())) == sorted(CASES)


def test_case_filter_distinguishes_other_families_from_typos():
    def item(name):
        return SimpleNamespace(
            originalname="test_model_e2e",
            callspec=SimpleNamespace(
                params={"case_name": name},
            ),
        )

    assert _missing_case_names({"other-case"}, [item(None), item("other-case")]) == []
    assert _missing_case_names({"typo"}, [item(None), item("other-case")]) == ["typo"]
