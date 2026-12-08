# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoCBert E2E testcase selection behavior."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from families.roc_bert.tests.conftest import (
    _known_testcases as conftest_known_testcases,
    _models_from_file,
)
from families.roc_bert.tests.test_e2e import _known_testcases, _resolve_selection


def test_known_testcases_counts_only_case_name_on_e2e_test_items():
    items = [
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(
                params={"case_name": "roc-bert-base-zh-adversarial-fill-mask"}
            ),
        ),
        SimpleNamespace(
            originalname="test_e2e",
            callspec=SimpleNamespace(params={"case_name": "sibling-case"}),
        ),
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(params={"case_name": None}),
        ),
        SimpleNamespace(
            originalname="test_e2e_helper_unit",
            callspec=SimpleNamespace(params={"case_name": "not-an-e2e-endpoint"}),
        ),
        SimpleNamespace(
            originalname="test_reference_e2e",
            callspec=SimpleNamespace(params={"testcase": "legacy-alias-ignored"}),
        ),
    ]
    assert _known_testcases(items) == {"roc-bert-base-zh-adversarial-fill-mask", "sibling-case"}
    assert conftest_known_testcases(items) == {
        "roc-bert-base-zh-adversarial-fill-mask",
        "sibling-case",
    }


def test_explicit_family_with_unmatched_testcase_raises():
    with pytest.raises(pytest.UsageError, match="matched no cases"):
        _resolve_selection({"roc_bert"}, {"nonexistent-case"})


def test_other_family_selection_returns_empty():
    assert _resolve_selection({"bert"}, set()) == []


def test_empty_or_comment_only_models_file_raises(tmp_path):
    empty_file = tmp_path / "models.txt"
    empty_file.write_text("# comment only\n   \n", encoding="utf-8")
    with pytest.raises(pytest.UsageError, match="no model selectors"):
        _models_from_file(empty_file)


def test_unknown_or_deselected_testcase_fails_when_gpu_tests_deselected():
    repo_root = Path(__file__).resolve().parents[3]
    for case_arg in ("nonexistent-roc-bert-case", "roc-bert-base-zh-adversarial-fill-mask"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-m",
                "not gpu and not trt",
                "families/roc_bert/tests/test_e2e.py",
                "--e2e-testcase",
                case_arg,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == int(pytest.ExitCode.USAGE_ERROR), proc.stdout + proc.stderr
        assert "Unknown E2E testcase(s)" in (proc.stdout + proc.stderr)


class _ForeignItem(pytest.Item):
    def __init__(self, parent):
        super().__init__("test_e2e[synthetic-foreign-case]", parent)
        self.originalname = "test_e2e"
        self.callspec = SimpleNamespace(params={"case_name": "synthetic-foreign-case"})

    def runtest(self) -> None:
        return None


class _ForeignE2EPlugin:
    @staticmethod
    def pytest_collection_modifyitems(session, items) -> None:
        items.append(_ForeignItem.from_parent(session))


def test_foreign_synthetic_e2e_item_runs_while_roc_bert_skips(capsys, monkeypatch):
    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo_root)
    rc = pytest.main(
        [
            "families/roc_bert/tests/test_e2e.py",
            "--e2e-testcase",
            "synthetic-foreign-case",
        ],
        plugins=[_ForeignE2EPlugin()],
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    assert "1 passed" in captured.out and "1 skipped" in captured.out

    # Legitimate multi-family `--e2e-model` + `--e2e-testcase` where the foreign testcase IS
    # collected runs the foreign case while RoCBert skips cleanly.
    rc_foreign_model = pytest.main(
        [
            "families/roc_bert/tests/test_e2e.py",
            "--e2e-model",
            "foreign_family",
            "--e2e-testcase",
            "synthetic-foreign-case",
        ],
        plugins=[_ForeignE2EPlugin()],
    )
    captured_foreign = capsys.readouterr()
    assert rc_foreign_model == 0, captured_foreign.out + captured_foreign.err
    assert "1 passed" in captured_foreign.out and "1 skipped" in captured_foreign.out


def test_disjoint_or_deselected_model_fails_even_when_host_tests_exist():
    repo_root = Path(__file__).resolve().parents[3]
    for extra_args, expected_msg in (
        (
            ["--e2e-model", "roc_bert", "--e2e-testcase", "nonexistent-roc-bert-case"],
            "matched no cases",
        ),
        (
            [
                "--e2e-model",
                "roc_bert",
                "--e2e-testcase",
                "roc-bert-base-zh-two-masks-capital,nonexistent-roc-bert-case",
            ],
            "Unknown E2E testcase(s)",
        ),
        (
            [
                "--e2e-model",
                "other_family",
                "--e2e-testcase",
                "nonexistent-cross-family-case",
            ],
            "Unknown E2E testcase(s)",
        ),
        (
            ["--e2e-testcase", ""],
            "--e2e-testcase contained an empty selector",
        ),
        (
            ["--e2e-model", ","],
            "--e2e-model contained an empty selector",
        ),
        (
            ["--e2e-model", "roc_bert", "--e2e-model", ""],
            "--e2e-model contained an empty selector",
        ),
        (
            ["--e2e-models-file", ""],
            "--e2e-models-file path must not be empty",
        ),
        (
            [
                "--e2e-model",
                "roc-bert-base-zh-two-masks-capital,roc-bert-base-zh-adversarial-fill-mask",
                "-k",
                "two-masks",
            ],
            "left deselected or missing E2E testcases",
        ),
        (
            ["-m", "not gpu and not trt", "--e2e-model", "roc_bert"],
            "left deselected or missing E2E testcases",
        ),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "families/roc_bert/tests/test_support.py",
                "families/roc_bert/tests/test_e2e.py",
                *extra_args,
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == int(pytest.ExitCode.USAGE_ERROR), proc.stdout + proc.stderr
        assert expected_msg in (proc.stdout + proc.stderr)
