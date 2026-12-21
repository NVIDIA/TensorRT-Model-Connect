# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for E2E case selection, evidence reporting, and TF32 restoration."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from families.video_llava.tests import test_e2e as e2e


def test_case_owned_by_another_family_is_skipped():
    target = "other-family-case"
    config = SimpleNamespace(
        getoption=lambda key, default=None: [target] if key == "--e2e-testcase" else default
    )
    other = SimpleNamespace(
        originalname="test_other_e2e", callspec=SimpleNamespace(params={"case_name": target})
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[other]))
    with pytest.raises(pytest.skip.Exception, match="Another testcase"):
        e2e._check_selection(request, next(iter(e2e.MANIFESTS)))


def test_explicit_family_with_unmatched_testcase_fails():
    config = SimpleNamespace(
        getoption=lambda key, default=None: (
            ["video_llava"]
            if key == "--e2e-model"
            else ["nonexistent-case"]
            if key == "--e2e-testcase"
            else default
        )
    )
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[]))
    with pytest.raises(pytest.fail.Exception, match="No Video-LLaVA case matches"):
        e2e._check_selection(request, next(iter(e2e.MANIFESTS)))


def test_reports_reference_checks_passed(monkeypatch, tmp_path):
    from tools.e2e_report import _assessment

    report = {"status": "passed"}

    def retain(name, payload):
        assert name == "reference_comparison"
        for side in ("native", "reference"):
            path = payload[side]
            payload[side] = {"artifact": path.name, "size_bytes": path.stat().st_size}
        report["reference_comparison"] = payload

    monkeypatch.setattr(e2e, "record_evidence", retain)
    e2e._record_comparison(
        tmp_path,
        {"text": "Car.", "token_ids": [2289, 29889, 2]},
        {"reference_text": "Car.", "reference_ids": [2289, 29889, 2]},
        "car",
    )
    assert _assessment(report)["label"] == "Reference checks passed"


def test_fp32_reference_restores_tf32_on_error():
    fake = SimpleNamespace(
        precision="high",
        backends=SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True)),
    )
    fake.get_float32_matmul_precision = lambda: fake.precision
    fake.set_float32_matmul_precision = lambda val: setattr(fake, "precision", val)
    with pytest.raises(RuntimeError, match="boom"):
        with e2e._fp32_reference(fake):
            assert fake.precision == "highest"
            assert not fake.backends.cudnn.allow_tf32
            raise RuntimeError("boom")
    assert fake.precision == "high"
    assert fake.backends.cudnn.allow_tf32


def test_tokenizer_probe_uses_utf8_encoding(monkeypatch, tmp_path):
    from families.video_llava.tests.tokenizer_parity import STRINGS, check_tokenizer

    class Oracle:
        @staticmethod
        def from_file(_):
            return SimpleNamespace(
                get_vocab_size=lambda: 10,
                encode=lambda _: SimpleNamespace(ids=[1, 7]),
                decode=lambda _ids, skip_special_tokens=True: "café",
            )

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Oracle))
    monkeypatch.setattr(subprocess, "_text_encoding", lambda: "ascii")
    probe = tmp_path / "probe"
    probe.write_text('#!/bin/sh\ncat "$1"\n', encoding="utf-8")
    probe.chmod(0o755)
    output = tmp_path / "probe-out.json"
    output.write_text(
        json.dumps(
            {"encoded": [{"ids": [1, 7], "text": "café"}] * len(STRINGS), "decoded": []},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    check_tokenizer(probe, output)
