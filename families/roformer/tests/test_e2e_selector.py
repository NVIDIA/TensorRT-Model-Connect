# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-collected CPU unit tests for RoFormer E2E selector and read-only external file staging."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest.outcomes import Failed, Skipped

from families.roformer.tests import test_e2e as e2e


class _FakeConfig:
    def __init__(self, opts: dict[str, object]):
        self._opts = opts

    def getoption(self, name: str):
        return self._opts.get(name)


def _fake_item(case_name: str | None, func_name: str = "test_e2e"):
    return SimpleNamespace(
        originalname=func_name,
        callspec=SimpleNamespace(params={"case_name": case_name}),
    )


def test_disjoint_model_and_testcase_filters_raise_usage_error():
    with pytest.raises(pytest.UsageError, match="matched no cases"):
        e2e._resolve_selection(
            _FakeConfig(
                {
                    "--e2e-model": ["roformer"],
                    "--e2e-testcase": ["unrelated-testcase"],
                }
            )
        )
    with pytest.raises(pytest.UsageError, match="matched no cases"):
        e2e._resolve_selection(
            _FakeConfig(
                {
                    "--e2e-model": ["peptideclm-23m-all-single-mask"],
                    "--e2e-testcase": ["peptideclm-23m-all-two-masks"],
                }
            )
        )


def test_testcase_only_selection_fails_on_unknown_and_skips_when_other_family_owns():
    # Unknown testcase across the entire collected session fails closed
    unknown_req = SimpleNamespace(
        config=_FakeConfig({"--e2e-testcase": ["nobody-owns-this"]}),
        session=SimpleNamespace(items=[_fake_item(None)]),
    )
    with pytest.raises(Failed, match="matched no collected cases"):
        e2e._validate_testcase_selection(None, unknown_req)

    # Testcase owned by another collected family skips cleanly on RoFormer's sentinel item
    sibling_req = SimpleNamespace(
        config=_FakeConfig({"--e2e-testcase": ["sibling-family-case"]}),
        session=SimpleNamespace(items=[_fake_item(None), _fake_item("sibling-family-case")]),
    )
    with pytest.raises(Skipped, match="another collected family"):
        e2e._validate_testcase_selection(None, sibling_req)


def test_stage_model_dir_does_not_mutate_readonly_partial_tokenizer_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ckpt = tmp_path / "ro_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "roformer"}', encoding="utf-8")
    ro_tok = ckpt / "tokenizer"
    ro_tok.mkdir()
    (ro_tok / "new_vocab.txt").write_text("[PARTIAL_CKPT_VOCAB]\n", encoding="utf-8")
    ro_tok.chmod(0o555)

    ext = tmp_path / "external" / "tokenizer"
    ext.mkdir(parents=True)
    (ext / "new_vocab.txt").write_text("[EXTERNAL_COMPLETE_VOCAB]\n", encoding="utf-8")
    (ext / "new_splits.txt").write_text("C N\n", encoding="utf-8")

    monkeypatch.setenv(e2e.CHECKPOINT_OVERRIDE_ENV, str(ckpt))
    monkeypatch.setenv(e2e.EXTERNAL_FILES_ENV, str(tmp_path / "external"))
    try:
        manifest = e2e.MANIFESTS["peptideclm-23m-all"]
        staged, vocab_file, splits_file = e2e._stage_model_dir(manifest, tmp_path / "work")
        assert staged != ckpt
        assert not (staged / "tokenizer").is_symlink()
        assert vocab_file.is_file() and splits_file.is_file()
        assert vocab_file.read_text(encoding="utf-8") == "[EXTERNAL_COMPLETE_VOCAB]\n"
        assert splits_file.read_text(encoding="utf-8") == "C N\n"
        assert not (ro_tok / "new_splits.txt").exists()
    finally:
        ro_tok.chmod(0o755)


def test_collection_hook_rejects_unknown_testcase_even_under_host_only_markers():
    from families.roformer.tests import conftest as roformer_conftest

    roformer_item = SimpleNamespace(
        fspath="families/roformer/tests/test_support.py",
        originalname="test_support",
    )
    e2e_sentinel = SimpleNamespace(
        fspath="families/roformer/tests/test_e2e.py",
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"case_name": None}),
    )
    with pytest.raises(pytest.UsageError, match="matched no collected cases"):
        roformer_conftest.pytest_collection_modifyitems(
            _FakeConfig({"--e2e-testcase": ["unknown-case"]}),
            [roformer_item, e2e_sentinel],
        )

    sibling_e2e = SimpleNamespace(
        fspath="families/esm/tests/test_e2e.py",
        originalname="test_e2e",
        callspec=SimpleNamespace(params={"case_name": "sibling-case"}),
    )
    roformer_conftest.pytest_collection_modifyitems(
        _FakeConfig({"--e2e-testcase": ["sibling-case"]}),
        [roformer_item, e2e_sentinel, sibling_e2e],
    )

    # Disjoint --e2e-model + --e2e-testcase fails during host-only collection (no test_e2e items)
    with pytest.raises(pytest.UsageError, match="matched no cases"):
        roformer_conftest.pytest_collection_modifyitems(
            _FakeConfig({"--e2e-model": ["roformer"], "--e2e-testcase": ["other-case"]}),
            [roformer_item],
        )

    # Comma-only --e2e-model must not disable the testcase-only unknown guard
    with pytest.raises(pytest.UsageError, match="matched no collected cases"):
        roformer_conftest.pytest_collection_modifyitems(
            _FakeConfig({"--e2e-model": [","], "--e2e-testcase": ["unknown-case"]}),
            [roformer_item, e2e_sentinel],
        )


def test_e2e_module_imports_without_smilespe_installed(monkeypatch: pytest.MonkeyPatch):
    import importlib.util
    import sys

    monkeypatch.setitem(sys.modules, "SmilesPE", None)
    monkeypatch.setitem(sys.modules, "SmilesPE.tokenizer", None)
    monkeypatch.delitem(sys.modules, "families.roformer.tests.reference_tokenizer", raising=False)
    spec = importlib.util.spec_from_file_location(
        "families.roformer.tests._isolated_e2e", e2e.__file__
    )
    assert spec is not None and spec.loader is not None
    isolated = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, isolated)
    spec.loader.exec_module(isolated)
    assert "peptideclm-23m-all-single-mask" in isolated.CASES


def test_reference_tokenizer_crlf_merge_rules(tmp_path: Path):
    pytest.importorskip("SmilesPE")
    pytest.importorskip("transformers")
    from families.roformer.tests.reference_tokenizer import SMILES_SPE_Tokenizer

    vocab_p = tmp_path / "vocab.txt"
    splits_p = tmp_path / "splits.txt"
    vocab_p.write_bytes(b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\nN\nCN\n")
    splits_p.write_bytes(b"C N\r\r\n")
    tok = SMILES_SPE_Tokenizer(vocab_p, splits_p)
    assert tok.encode("CN") == [2, 7, 3]
