# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for preflight and the case report contract."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from families.llava_onevision.tests import test_e2e as e2e


def test_a_case_owned_by_another_family_is_deselected_without_error():
    target = "other-video-case"
    config = SimpleNamespace(getoption=lambda key, default=None: [target] if key == "--e2e-testcase" else default)
    other = SimpleNamespace(originalname="test_generation_e2e", callspec=SimpleNamespace(params={"case_name": target}))
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[other]))
    with pytest.raises(pytest.skip.Exception, match="Another testcase"):
        e2e._check_selection(request, next(iter(e2e.MANIFESTS)))


def test_reports_independent_token_comparison(monkeypatch, tmp_path):
    from tools.e2e_report import _assessment

    def retain(name, payload):
        assert name == "reference_comparison"
        for side in ("native", "reference"):
            path = payload[side]
            payload[side] = {"artifact": path.name, "size_bytes": path.stat().st_size}
        report["reference_comparison"] = payload

    monkeypatch.setattr(e2e, "record_evidence", retain)
    report = {"status": "passed"}
    e2e._record_comparison(tmp_path, {"text": "Red.", "token_ids": [6033, 13, 151645]},
                           {"reference_text": "Red.", "reference_ids": [6033, 13, 151645]}, "red")
    assert _assessment(report)["label"] == "Reference checks passed"


def test_fp32_reference_disables_and_restores_both_tf32_controls():
    fake = SimpleNamespace(
        precision="high",
        backends=SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True)),
    )
    fake.get_float32_matmul_precision = lambda: fake.precision
    fake.set_float32_matmul_precision = lambda value: setattr(fake, "precision", value)
    with pytest.raises(RuntimeError, match="force restoration"):
        with e2e._fp32_reference(fake):
            assert fake.precision == "highest"
            assert not fake.backends.cudnn.allow_tf32
            raise RuntimeError("force restoration")
    assert fake.precision == "high" and fake.backends.cudnn.allow_tf32


def test_tokenizer_probe_does_not_use_locale_encoding(monkeypatch, tmp_path):
    from families.llava_onevision.tests.tokenizer_parity import STRINGS, check_tokenizer

    class Oracle:
        @staticmethod
        def from_file(_):
            return SimpleNamespace(
                encode=lambda _: SimpleNamespace(ids=[7]), decode=lambda _: "café",
            )

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Oracle))
    monkeypatch.setattr(subprocess, "_text_encoding", lambda: "ascii")
    probe = tmp_path / "probe"
    probe.write_text('#!/bin/sh\ncat "$1"\n', encoding="utf-8")
    probe.chmod(0o755)
    output = tmp_path / "probe-output.json"
    output.write_text(json.dumps([{"ids": [7], "text": "café"}] * len(STRINGS), ensure_ascii=False),
                      encoding="utf-8")
    check_tokenizer(probe, output)
