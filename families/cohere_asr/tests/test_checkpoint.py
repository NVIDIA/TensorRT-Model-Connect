# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest

from . import test_e2e as e2e


@pytest.fixture
def resolve(monkeypatch):
    monkeypatch.delenv("TRTMC_COHERE_ASR_MODEL_DIR", raising=False)
    monkeypatch.delenv("TRTMC_COHERE_ASR_BUNDLE", raising=False)
    download = Mock()
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    return download


def test_qualification_resolves_manifest_snapshot(resolve, tmp_path):
    snapshot = tmp_path / "snapshots" / e2e.MANIFEST["hf_revision"]
    snapshot.mkdir(parents=True)
    resolve.return_value = str(snapshot)
    assert e2e._qualification_snapshot() == snapshot.resolve()
    resolve.assert_called_once_with(
        repo_id=e2e.MANIFEST["hf_id"], revision=e2e.MANIFEST["hf_revision"], local_files_only=True
    )


def test_wrong_revision_cannot_record_pinned_evidence(resolve, tmp_path, monkeypatch):
    wrong = tmp_path / "snapshots" / ("0" * 40)
    wrong.mkdir(parents=True)
    resolve.return_value = str(wrong)
    record = Mock()
    monkeypatch.setattr(e2e, "record_evidence", record)
    config = Mock()
    config.getoption.side_effect = lambda option: (
        ["cohere_asr"] if option == "--e2e-model" else None
    )
    with pytest.raises(ValueError, match="manifest revision"):
        e2e.test_arabic_transcription_e2e(e2e.MANIFEST["testcases"][0]["name"], config, tmp_path)
    record.assert_not_called()


@pytest.mark.parametrize("key", ["TRTMC_COHERE_ASR_MODEL_DIR", "TRTMC_COHERE_ASR_BUNDLE"])
def test_local_override_cannot_qualify(resolve, tmp_path, monkeypatch, key):
    monkeypatch.setenv(key, str(tmp_path))
    with pytest.raises(ValueError, match=key):
        e2e._qualification_snapshot()
    resolve.assert_not_called()
