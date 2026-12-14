# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from .test_e2e import _assert_correctness


def test_second_mode_failure_keeps_the_first_answer_in_history(tmp_path, monkeypatch, tokenizer):
    from tools import e2e_evidence
    from . import test_e2e as e2e

    case_name = "muse-glimmer-nvfp4"
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setattr(e2e, "_require_selected", lambda *args: None)
    monkeypatch.setattr(e2e, "_required_environment", lambda: (tmp_path / "trtmc", tmp_path))
    monkeypatch.setattr(e2e, "_checkpoint", lambda manifest: tmp_path)
    monkeypatch.setattr(e2e, "_build_bundle", lambda *args: None)
    inspect = SimpleNamespace(stdout='{"family":"muse_glimmer","task":"text_generation"}')
    monkeypatch.setattr(e2e.subprocess, "run", Mock(return_value=inspect))
    answer = {"text": tokenizer.decode([6, 7]), "token_ids": [6, 7]}
    monkeypatch.setattr(e2e, "_run_native", Mock(side_effect=[answer, RuntimeError("second mode failed")]))
    recorder = e2e_evidence.Evidence(tmp_path / "report", family="muse_glimmer", case=case_name,
                                     source_revision="a" * 40, roots=(tmp_path,))
    token = e2e_evidence._ACTIVE.set(recorder)
    try:
        with pytest.raises(RuntimeError, match="second mode failed"):
            e2e.test_e2e(case_name, SimpleNamespace(config=None), tmp_path)
    finally:
        e2e_evidence._ACTIVE.reset(token)
    assert recorder.data["inputs"]["case"]["enable_thinking"] is True
    assert recorder.data["native"] is None
    assert any(row["name"] == "native" and row["value"] == {**answer, "enable_thinking": False}
               for row in recorder.data["observations"])


@pytest.fixture
def tokenizer():
    words = [
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "assistant",
        "to=user",
        "to=self",
        "ice",
        "Gibbs",
        "The chemical potentials of liquid water and ice are equal.",
        "Liquid water and ice have unequal chemical potentials.",
        "The chemical potential of ice equals that of liquid water.",
        "Ice and liquid water do not have equal chemical potentials.",
        "Ice melts; liquid water and vapor have equal chemical potentials.",
    ]
    tokenizer = Tokenizer(WordLevel(dict(zip(words, range(len(words))))))
    tokenizer.add_special_tokens(words[:3])
    return tokenizer


@pytest.mark.parametrize(
    ("thinking", "ids", "error"),
    [
        (False, [6, 7], None),
        (False, [8], None),
        (False, [9], "gibbs"),
        (True, [2, 0, 3, 4, 1, 10], None),
        (False, [11], "gibbs"),
        (False, [12], "gibbs"),
        (True, [5, 1, 2, 0, 3, 4, 1, 6, 7], None),
        (False, [5, 1, 6, 7], "unexpected turn"),
        (True, [3, 4, 6, 7], "no generated public turn"),
        (True, [5, 1, 6, 7, 2, 0, 3, 4, 1, 7], "ice"),
        (True, [2, 0, 3, 5, 1, 6, 7], "not addressed to the user"),
        (False, [6, 7] * 8, "token budget"),
    ],
)
def test_public_answer(tokenizer, thinking, ids, error):
    payload = {"token_ids": ids, "text": tokenizer.decode(ids)}
    case = {
        "max_new_tokens": 12,
        "enable_thinking": thinking,
        "expected_terms": [["ice"]],
        "phase_energy_terms": ["gibbs"],
    }
    if error is None:
        _assert_correctness(payload, case, tokenizer)
    else:
        with pytest.raises(AssertionError, match=error):
            _assert_correctness(payload, case, tokenizer)
