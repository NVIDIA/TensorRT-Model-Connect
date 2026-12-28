# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline regression tests for the GLM4 BF16 E2E teacher-forced near-tie oracle."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from families.glm4.tests import test_e2e
from tools import e2e_evidence
from tools.e2e_evidence import Evidence
from tools.e2e_report import _assessment as report_assessment

_ENGLISH_CASE = "glm-z1-32b-0414-english"
_CHINESE_CASE = "glm-z1-32b-0414-chinese"
_NIGHTLY_NATIVE_IDS = [220, 101961, 374, 264, 830, 5114, 13, 576]
_NIGHTLY_NATIVE_TEXT = " 42 is a true statement. The"
_NIGHTLY_REFERENCE_IDS = [220, 101961, 374, 458, 3110, 315, 279, 46163]
_NIGHTLY_REFERENCE_TEXT = " 42 is an example of the multiplication"
_NIGHTLY_GAPS = [0.0, 0.0, 0.0, 0.125, 0.0, 0.0, 0.0, 0.0]
_EOS_IDS = {151329, 151336, 151338}


def _fake_request(
    case_name: str,
    tmp_path: Path,
    *,
    models: list[str] | None = None,
    extra_items: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    options = {
        "--e2e-model": ["glm4"] if models is None else models,
        "--e2e-testcase": [case_name],
        "--e2e-models-file": None,
    }
    collected = [
        SimpleNamespace(
            originalname="test_glm4_e2e",
            callspec=SimpleNamespace(params={"case_name": name}),
        )
        for name in test_e2e._CASES
    ]
    if extra_items:
        collected.extend(extra_items)
    checkpoint = tmp_path / "checkpoint"
    bundle = tmp_path / "glm4.bundle"
    return SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=collected),
        getfixturevalue=lambda name: {"_checkpoint": checkpoint, "_engine": bundle}[name],
    )


def test_e2e_accepts_issue_4098_one_ulp_near_tie_replay_and_records_reference_badge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replays the exact #4098 GB300 nightly divergence (264 vs 458, 0.125 BF16 gap)."""
    monkeypatch.setattr(
        test_e2e,
        "_run_native",
        lambda bundle, input_file, max_new_tokens: {
            "token_ids": list(_NIGHTLY_NATIVE_IDS),
            "text": _NIGHTLY_NATIVE_TEXT,
        },
    )
    monkeypatch.setattr(
        test_e2e,
        "_run_reference",
        lambda *args, **kwargs: (
            {
                "reference_ids": list(_NIGHTLY_REFERENCE_IDS),
                "reference_text": _NIGHTLY_REFERENCE_TEXT,
                "decoded_native_text": _NIGHTLY_NATIVE_TEXT,
                "teacher_forced_gaps": list(_NIGHTLY_GAPS),
                "eos_token_ids": set(_EOS_IDS),
            }
            if len(args) >= 4
            else (list(_NIGHTLY_REFERENCE_IDS), _NIGHTLY_REFERENCE_TEXT)
        ),
    )

    recorder = Evidence(
        tmp_path / "evidence",
        family="glm4",
        case=_ENGLISH_CASE,
        source_revision="a" * 40,
        roots=(tmp_path,),
    )
    token = e2e_evidence._ACTIVE.set(recorder)
    try:
        test_e2e.test_glm4_e2e(_ENGLISH_CASE, _fake_request(_ENGLISH_CASE, tmp_path), tmp_path)
    finally:
        e2e_evidence._ACTIVE.reset(token)

    assert recorder.data["inputs"]["prompt"] == test_e2e._CASES[_ENGLISH_CASE]["prompt"]
    assert recorder.data["native"]["text"] == _NIGHTLY_NATIVE_TEXT
    assert recorder.data["reference"]["reference_text"] == _NIGHTLY_REFERENCE_TEXT
    assert recorder.data["reference"]["decoded_native_text"] == _NIGHTLY_NATIVE_TEXT
    assert recorder.data["reference"]["teacher_forced_gaps"] == _NIGHTLY_GAPS
    comparison = recorder.data["reference_comparison"]
    assert comparison["native_token_ids"] == _NIGHTLY_NATIVE_IDS
    assert comparison["reference_token_ids"] == _NIGHTLY_REFERENCE_IDS
    assert comparison["teacher_forced_gaps"] == _NIGHTLY_GAPS
    assert json.loads(
        (tmp_path / "evidence" / comparison["reference"]["artifact"]).read_text(encoding="utf-8")
    ) == {"token_ids": _NIGHTLY_REFERENCE_IDS, "text": _NIGHTLY_REFERENCE_TEXT}
    assert json.loads(
        (tmp_path / "evidence" / comparison["decoded_native"]["artifact"]).read_text(
            encoding="utf-8"
        )
    ) == {"token_ids": _NIGHTLY_NATIVE_IDS, "text": _NIGHTLY_NATIVE_TEXT}
    verdict = report_assessment({**recorder.data, "status": "passed"})
    assert verdict["kind"] == "reference", verdict


def test_e2e_eos_only_continuation_records_nonempty_artifacts_and_reference_badge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        test_e2e,
        "_run_native",
        lambda bundle, input_file, max_new_tokens: {"token_ids": [151329], "text": ""},
    )
    monkeypatch.setattr(
        test_e2e,
        "_run_reference",
        lambda *args, **kwargs: {
            "reference_ids": [151329],
            "reference_text": "",
            "decoded_native_text": "",
            "teacher_forced_gaps": [0.0],
            "eos_token_ids": set(_EOS_IDS),
            "vocab_size": 151343,
        },
    )

    recorder = Evidence(
        tmp_path / "evidence_eos",
        family="glm4",
        case=_ENGLISH_CASE,
        source_revision="b" * 40,
        roots=(tmp_path,),
    )
    token = e2e_evidence._ACTIVE.set(recorder)
    try:
        test_e2e.test_glm4_e2e(_ENGLISH_CASE, _fake_request(_ENGLISH_CASE, tmp_path), tmp_path)
    finally:
        e2e_evidence._ACTIVE.reset(token)

    comparison = recorder.data["reference_comparison"]
    assert comparison["native"]["size_bytes"] > 0
    assert comparison["reference"]["size_bytes"] > 0
    verdict = report_assessment({**recorder.data, "status": "passed"})
    assert verdict["kind"] == "reference", verdict


def test_e2e_rejects_defective_non_near_tie_divergence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Rejects an English wrong token outside 0.25 and any Chinese token/punctuation change."""
    monkeypatch.setattr(
        test_e2e,
        "_run_native",
        lambda bundle, input_file, max_new_tokens: {
            "token_ids": [220, 101961, 374, 830, 5114, 13, 576, 279],
            "text": " 42 is true statement. The the",
        },
    )
    monkeypatch.setattr(
        test_e2e,
        "_run_reference",
        lambda *args, **kwargs: {
            "reference_ids": list(_NIGHTLY_REFERENCE_IDS),
            "reference_text": _NIGHTLY_REFERENCE_TEXT,
            "decoded_native_text": " 42 is true statement. The the",
            "teacher_forced_gaps": [0.0, 0.0, 0.0, 1.75, 0.0, 0.0, 0.0, 0.0],
            "eos_token_ids": set(_EOS_IDS),
        },
    )

    with pytest.raises(AssertionError, match="1.75"):
        test_e2e.test_glm4_e2e(_ENGLISH_CASE, _fake_request(_ENGLISH_CASE, tmp_path), tmp_path)

    # Chinese case preserves exact token-ID and text parity even for a <=0.25 gap.
    monkeypatch.setattr(
        test_e2e,
        "_run_native",
        lambda bundle, input_file, max_new_tokens: {
            "token_ids": [98707, 98986, 98528, 100422, 8994, 13699, 766, 397],
            "text": "花落知多少。\n<think>\n",
        },
    )
    monkeypatch.setattr(
        test_e2e,
        "_run_reference",
        lambda *args, **kwargs: {
            "reference_ids": [98707, 98986, 98528, 100422, 93638, 13699, 766, 397],
            "reference_text": "花落知多少？\n<think>\n",
            "decoded_native_text": "花落知多少。\n<think>\n",
            "teacher_forced_gaps": [0.0, 0.0, 0.0, 0.0, 0.125, 0.0, 0.0, 0.0],
            "eos_token_ids": set(_EOS_IDS),
        },
    )

    with pytest.raises(AssertionError, match="native token IDs"):
        test_e2e.test_glm4_e2e(_CHINESE_CASE, _fake_request(_CHINESE_CASE, tmp_path), tmp_path)


@pytest.mark.parametrize(
    ("name", "allow_near_tie", "overrides", "expected_passed"),
    [
        (
            "exact_parity_exact_match",
            False,
            {
                "native_ids": _NIGHTLY_REFERENCE_IDS,
                "native_text": _NIGHTLY_REFERENCE_TEXT,
                "decoded_native_text": _NIGHTLY_REFERENCE_TEXT,
                "reference_text": _NIGHTLY_REFERENCE_TEXT,
                "teacher_forced_gaps": [0.0] * 8,
            },
            True,
        ),
        ("exact_parity_rejects_one_ulp_near_tie", False, {}, False),
        (
            "exact_parity_rejects_missing_reference_text",
            False,
            {
                "native_ids": _NIGHTLY_REFERENCE_IDS,
                "native_text": _NIGHTLY_REFERENCE_TEXT,
                "decoded_native_text": _NIGHTLY_REFERENCE_TEXT,
                "reference_text": None,
                "teacher_forced_gaps": [0.0] * 8,
            },
            False,
        ),
        (
            "exact_parity_rejects_reference_text_mismatch",
            False,
            {
                "native_ids": _NIGHTLY_REFERENCE_IDS,
                "native_text": _NIGHTLY_REFERENCE_TEXT,
                "decoded_native_text": _NIGHTLY_REFERENCE_TEXT,
                "reference_text": "different",
                "teacher_forced_gaps": [0.0] * 8,
            },
            False,
        ),
        (
            "near_tie_exact_match",
            True,
            {
                "native_ids": _NIGHTLY_REFERENCE_IDS,
                "native_text": _NIGHTLY_REFERENCE_TEXT,
                "decoded_native_text": _NIGHTLY_REFERENCE_TEXT,
                "teacher_forced_gaps": [0.0] * 8,
            },
            True,
        ),
        ("issue_4098_one_ulp_near_tie", True, {}, True),
        (
            "exact_boundary_two_ulps",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0]},
            True,
        ),
        (
            "valid_early_eos_stop",
            True,
            {
                "native_ids": [220, 101961, 151329],
                "native_text": " 42",
                "decoded_native_text": " 42",
                "teacher_forced_gaps": [0.0, 0.0, 0.125],
            },
            True,
        ),
        (
            "defect_2x_attn_scale_0.375",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, 0.0, 0.375, 0.0, 0.0, 0.0]},
            False,
        ),
        (
            "defect_2x_attn_scale_english_0.75",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0]},
            False,
        ),
        (
            "defect_wrong_step3_token_1.75",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, 1.75, 9.875, 0.0, 0.0, 5.0625]},
            False,
        ),
        (
            "defect_wrong_arithmetic_6.8125",
            True,
            {"teacher_forced_gaps": [0.0, 6.8125, 0.0, 0.375, 2.5, 0.0, 0.0, 0.0]},
            False,
        ),
        ("decoded_text_mismatch", True, {"native_text": " 42 is a false statement. The"}, False),
        (
            "premature_stop_without_eos",
            True,
            {
                "native_ids": [220, 101961, 374],
                "native_text": " 42 is",
                "decoded_native_text": " 42 is",
                "teacher_forced_gaps": [0.0, 0.0, 0.0],
            },
            False,
        ),
        (
            "generated_past_eos_rejected",
            True,
            {"native_ids": [220, 151329, 374, 264, 830, 5114, 13, 576]},
            False,
        ),
        ("reference_premature_stop_without_eos", True, {"reference_ids": [220, 101961, 374]}, False),
        (
            "reference_generated_past_eos_rejected",
            True,
            {"reference_ids": [220, 151329, 374, 458, 3110, 315, 279, 46163]},
            False,
        ),
        (
            "reference_out_of_vocab_rejected",
            True,
            {
                "reference_ids": [220, 101961, 374, 151343, 3110, 315, 279, 46163],
                "vocab_size": 151343,
            },
            False,
        ),
        (
            "native_out_of_vocab_rejected",
            True,
            {"native_ids": [220, 101961, 374, 151343, 830, 5114, 13, 576], "vocab_size": 151343},
            False,
        ),
        (
            "empty_native_output",
            True,
            {
                "native_ids": [],
                "native_text": "",
                "decoded_native_text": "",
                "teacher_forced_gaps": [],
            },
            False,
        ),
        (
            "exceeds_max_new_tokens",
            True,
            {
                "native_ids": [*_NIGHTLY_NATIVE_IDS, 13],
                "teacher_forced_gaps": [*_NIGHTLY_GAPS, 0.0],
            },
            False,
        ),
        ("mismatched_gap_count", True, {"teacher_forced_gaps": _NIGHTLY_GAPS[:-1]}, False),
        (
            "nan_gap_rejected",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, math.nan, 0.0, 0.0, 0.0, 0.0]},
            False,
        ),
        (
            "inf_gap_rejected",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, math.inf, 0.0, 0.0, 0.0, 0.0]},
            False,
        ),
        (
            "negative_gap_rejected",
            True,
            {"teacher_forced_gaps": [0.0, 0.0, 0.0, -0.125, 0.0, 0.0, 0.0, 0.0]},
            False,
        ),
    ],
)
def test_compare_greedy_continuation_contract(
    name: str, allow_near_tie: bool, overrides: dict[str, object], expected_passed: bool
) -> None:
    kwargs: dict[str, object] = {
        "native_ids": list(_NIGHTLY_NATIVE_IDS),
        "native_text": _NIGHTLY_NATIVE_TEXT,
        "decoded_native_text": _NIGHTLY_NATIVE_TEXT,
        "reference_ids": list(_NIGHTLY_REFERENCE_IDS),
        "reference_text": _NIGHTLY_REFERENCE_TEXT,
        "teacher_forced_gaps": list(_NIGHTLY_GAPS),
        "max_new_tokens": 8,
        "eos_token_ids": set(_EOS_IDS),
        "allow_near_tie": allow_near_tie,
    }
    kwargs.update(overrides)
    passed, checks, message = test_e2e._compare_greedy_continuation(**kwargs)
    assert passed is expected_passed, f"{name}: {message}"
    assert checks
    assert passed == all(bool(check["passed"]) for check in checks)


def test_compare_greedy_continuation_defaults_to_exact_parity() -> None:
    passed, _checks, message = test_e2e._compare_greedy_continuation(
        native_ids=list(_NIGHTLY_NATIVE_IDS),
        native_text=_NIGHTLY_NATIVE_TEXT,
        decoded_native_text=_NIGHTLY_NATIVE_TEXT,
        reference_ids=list(_NIGHTLY_REFERENCE_IDS),
        reference_text=_NIGHTLY_REFERENCE_TEXT,
        teacher_forced_gaps=list(_NIGHTLY_GAPS),
        max_new_tokens=8,
        eos_token_ids=set(_EOS_IDS),
    )
    assert not passed
    assert "native token IDs" in message


def test_teacher_forced_gaps_tracks_kv_steps_and_rejects_invalid_inputs() -> None:
    import torch

    # Padded projection rows (indices 4 and 5) exceed every valid tokenizer logit (indices 0..3)
    # and must not distort the max or be accepted as valid chosen token IDs.
    decoy_prefill = torch.tensor([100.0, 0.0, 0.0, 0.0, 120.0, 120.0], dtype=torch.bfloat16)
    step_logits = [
        torch.tensor([1.0, 10.0, 5.0, 2.0, 99.0, 99.0], dtype=torch.bfloat16),
        torch.tensor([19.25, 19.375, 17.5, 12.0, 99.0, 99.0], dtype=torch.bfloat16),
        torch.tensor([2.0, 3.0, 20.625, 18.75, 99.0, 99.0], dtype=torch.bfloat16),
    ]
    seen_inputs: list[tuple[list[int], int | None]] = []

    class _MockModel:
        config = SimpleNamespace(vocab_size=6)

        def __call__(self, *, input_ids, past_key_values=None, use_cache=True):
            assert use_cache is True
            step = 0 if past_key_values is None else past_key_values
            seen_inputs.append((input_ids[0].tolist(), past_key_values))
            row = step_logits[step]
            if input_ids.shape[1] > 1:
                logits = torch.stack([decoy_prefill] * (input_ids.shape[1] - 1) + [row], dim=0).unsqueeze(0)
            else:
                logits = row.view(1, 1, -1).clone()
            return SimpleNamespace(logits=logits, past_key_values=step + 1)

    prompt = torch.tensor([[3, 2]], dtype=torch.long)
    gaps = test_e2e._teacher_forced_gaps(_MockModel(), prompt, [1, 0, 2], vocab_size=4)
    assert gaps == pytest.approx([0.0, 0.125, 0.0], abs=1e-6)
    assert seen_inputs == [([3, 2], None), ([1], 1), ([0], 2)]

    with pytest.raises(AssertionError, match="outside"):
        test_e2e._teacher_forced_gaps(_MockModel(), prompt, [1, 4, 2], vocab_size=4)
    with pytest.raises(AssertionError, match="outside"):
        test_e2e._teacher_forced_gaps(_MockModel(), prompt, [True], vocab_size=4)

    class _NanModel:
        config = SimpleNamespace(vocab_size=4)

        def __call__(self, *, input_ids, past_key_values=None, use_cache=True):
            logits = torch.tensor([[[1.0, float("nan"), 0.0, 0.0]]], dtype=torch.float32)
            return SimpleNamespace(logits=logits, past_key_values=1)

    with pytest.raises(AssertionError, match="non-finite"):
        test_e2e._teacher_forced_gaps(_NanModel(), prompt, [0], vocab_size=4)


def test_require_selected_ignores_non_e2e_items_with_case_name(tmp_path: Path) -> None:
    non_e2e_item = SimpleNamespace(
        originalname="test_helper_with_case_name",
        callspec=SimpleNamespace(params={"case_name": "typo-case"}),
    )
    request = _fake_request("typo-case", tmp_path, models=[], extra_items=[non_e2e_item])
    with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
        test_e2e._require_selected(_ENGLISH_CASE, request)


def test_run_reference_skips_teacher_forced_scoring_when_native_exceeds_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch
    import transformers

    class _FakeBatch(dict):
        def to(self, _device):
            return self

    class _FakeTokenizer:
        def __len__(self) -> int:
            return 10

        def __call__(self, _prompt: str, *, return_tensors: str):
            return _FakeBatch(input_ids=torch.tensor([[1, 2]], dtype=torch.long))

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            return ",".join(str(token) for token in ids)

    class _FakeModel:
        config = SimpleNamespace(vocab_size=16, eos_token_id=[9])

        def to(self, _device):
            return self

        def eval(self):
            return self

        def generate(self, *, input_ids, do_sample: bool, max_new_tokens: int):
            return torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **kw: _FakeTokenizer())
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakeModel()),
    )

    def _must_not_run(*_args, **_kwargs):
        raise AssertionError("_teacher_forced_gaps must not run for over-budget native_ids")

    monkeypatch.setattr(test_e2e, "_teacher_forced_gaps", _must_not_run)

    input_file = tmp_path / "prompt.txt"
    input_file.write_text("hi", encoding="utf-8")
    result = test_e2e._run_reference(
        tmp_path, input_file, {"max_new_tokens": 2, "min_prompt_tokens": 1}, [3, 4, 5]
    )
    assert result["teacher_forced_gaps"] == []
    assert result["reference_ids"] == [3, 4]


def test_run_reference_in_budget_excludes_padded_logits_and_separates_eos_configs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch
    import transformers

    class _FakeBatch(dict):
        def to(self, _device):
            return self

    class _FakeTokenizer:
        def __len__(self) -> int:
            return 4

        def __call__(self, _prompt: str, *, return_tensors: str):
            return _FakeBatch(input_ids=torch.tensor([[1, 2]], dtype=torch.long))

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            return ",".join(str(token) for token in ids)

    class _FakeModel:
        config = SimpleNamespace(vocab_size=6, eos_token_id=[2])
        generation_config = SimpleNamespace(eos_token_id=[3])

        def to(self, _device):
            return self

        def eval(self):
            return self

        def generate(self, *, input_ids, do_sample: bool, max_new_tokens: int):
            return torch.tensor([[1, 2, 3]], dtype=torch.long)

        def __call__(self, *, input_ids, past_key_values=None, use_cache=True):
            # Padded columns 4 and 5 carry 100.0; valid vocab is 0..3 with winner 1 (19.375) vs 2 (19.25).
            row = torch.tensor([1.0, 19.375, 19.25, 0.0, 100.0, 100.0], dtype=torch.bfloat16)
            logits = row.view(1, 1, -1).expand(1, input_ids.shape[1], -1).clone()
            return SimpleNamespace(logits=logits, past_key_values=1)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **kw: _FakeTokenizer())
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakeModel()),
    )

    input_file = tmp_path / "prompt.txt"
    input_file.write_text("hi", encoding="utf-8")
    result = test_e2e._run_reference(
        tmp_path, input_file, {"max_new_tokens": 4, "min_prompt_tokens": 1}, [2]
    )
    assert result["teacher_forced_gaps"] == pytest.approx([0.125], abs=1e-6)
    assert result["eos_token_ids"] == {2}
    assert result["reference_eos_token_ids"] == {3}

    passed, _checks, message = test_e2e._compare_greedy_continuation(
        native_ids=[2],
        native_text="2",
        decoded_native_text=result["decoded_native_text"],
        reference_ids=result["reference_ids"],
        reference_text=result["reference_text"],
        teacher_forced_gaps=result["teacher_forced_gaps"],
        max_new_tokens=4,
        eos_token_ids=result["eos_token_ids"],
        reference_eos_token_ids=result["reference_eos_token_ids"],
        vocab_size=result["vocab_size"],
        allow_near_tie=True,
    )
    assert passed, message


def test_glm4_e2e_is_marked_e2e() -> None:
    marks = {mark.name for mark in getattr(test_e2e.test_glm4_e2e, "pytestmark", [])}
    assert "e2e" in marks


def test_case_selection_accepts_foreign_e2e_and_ignores_non_e2e_units() -> None:
    items = [
        SimpleNamespace(
            originalname="test_glm4_e2e",
            path=Path("families/glm4/tests/test_e2e.py"),
            callspec=SimpleNamespace(params={"case_name": _ENGLISH_CASE}),
        ),
        SimpleNamespace(
            originalname="test_native_entity_tokenization",
            path=Path("families/luke/tests/test_e2e.py"),
            callspec=SimpleNamespace(params={"case_name": "luke-case"}),
        ),
        SimpleNamespace(
            originalname="test_non_e2e_helper",
            path=Path("families/glm4/tests/test_e2e_oracle.py"),
            callspec=SimpleNamespace(params={"case_name": "unit-only-case"}),
        ),
    ]
    options = {
        "--e2e-model": [],
        "--e2e-testcase": [f"luke-case,{_ENGLISH_CASE}"],
        "--e2e-models-file": None,
    }
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        session=SimpleNamespace(items=items),
    )
    test_e2e._require_selected(_ENGLISH_CASE, request)

    unit_options = {
        "--e2e-model": [],
        "--e2e-testcase": ["unit-only-case"],
        "--e2e-models-file": None,
    }
    unit_request = SimpleNamespace(
        config=SimpleNamespace(getoption=unit_options.__getitem__),
        session=SimpleNamespace(items=items),
    )
    with pytest.raises(pytest.fail.Exception, match="No collected E2E testcase"):
        test_e2e._require_selected(_ENGLISH_CASE, unit_request)
