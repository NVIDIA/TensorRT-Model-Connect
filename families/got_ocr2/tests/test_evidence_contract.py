# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace

import pytest

from families.got_ocr2.tests.reference import without_tf32
from families.got_ocr2.tests.test_e2e import CASES, _case_index, _normalize_transcript, _selection_decision


def test_inconsistent_selection_fails():
    case = next(iter(CASES))
    with pytest.raises(ValueError, match="does not own"):
        _selection_decision({"got_ocr2"}, {"other"}, case, {case, "other"}, False)
    with pytest.raises(ValueError, match="Uncollected"):
        _selection_decision(set(), {"misspelling"}, case, {case}, False)
    assert not _selection_decision(set(), {"other"}, case, {case, "other"}, False)
    assert _selection_decision(set(), {case}, case, {case}, False)


def test_reference_transcript_comparison_distinguishes_changed_numbers():
    reference = next(iter(CASES.values()))["reference_transcript"]
    assert _normalize_transcript(reference.upper() + "\n") == _normalize_transcript(reference)
    assert _normalize_transcript(reference.replace("42.00", "42.009")) != _normalize_transcript(reference)
    assert _normalize_transcript(reference.replace("1042", "10423")) != _normalize_transcript(reference)


def test_reference_restores_tf32_after_a_failure(monkeypatch):
    state = SimpleNamespace(precision="high")
    cudnn = SimpleNamespace(allow_tf32=True)
    module = SimpleNamespace(
        get_float32_matmul_precision=lambda: state.precision,
        set_float32_matmul_precision=lambda val: setattr(state, "precision", val),
        backends=SimpleNamespace(cudnn=cudnn),
    )
    monkeypatch.setitem(sys.modules, "torch", module)
    with pytest.raises(RuntimeError, match="generation failed"):
        with without_tf32():
            assert not cudnn.allow_tf32 and state.precision == "highest"
            raise RuntimeError("generation failed")
    assert cudnn.allow_tf32 and state.precision == "high"


@pytest.mark.parametrize("same_key", ["name", "bundle", "testcase"])
def test_case_index_rejects_duplicate_identifiers(same_key):
    first = {"name": "one", "bundle": "one.bundle", "testcases": [{"name": "one-case"}]}
    second = {"name": "two", "bundle": "two.bundle", "testcases": [{"name": "two-case"}]}
    if same_key == "testcase":
        second["testcases"] = first["testcases"]
    else:
        second[same_key] = first[same_key]
    with pytest.raises(ValueError, match=f"Duplicate.*{same_key}"):
        _case_index([first, second])


@pytest.mark.parametrize("model", ["got_ocr2", "PaddlePaddle/PP-Chart2Table_safetensors"])
def test_selection_matches_only_the_requested_chart_case(model):
    chart_case = "pp-chart2table-fp32-fruit-sales"
    selected = {
        case for case in CASES
        if _selection_decision({model}, {chart_case}, case, set(CASES), False)
    }
    assert selected == {chart_case}


def test_selection_rejects_invoice_case_for_chart_checkpoint():
    with pytest.raises(ValueError, match="does not own"):
        _selection_decision(
            {"PaddlePaddle/PP-Chart2Table_safetensors"}, {"got-ocr-2.0-hf-fp32-invoice"},
            "pp-chart2table-fp32-fruit-sales", set(CASES), False,
        )


def test_chart_transcript_requires_table_rows():
    from families.got_ocr2.tests.test_e2e import _visible_content

    case = CASES["pp-chart2table-fp32-fruit-sales"]
    expected = case["reference_transcript"]
    assert _visible_content(expected + "\n", case)
    assert not _visible_content(expected.replace("10\nBananas", "10 Bananas"), case)
