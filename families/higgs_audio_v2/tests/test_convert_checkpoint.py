# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Higgs Audio v2 checkpoint dependency staging."""

from __future__ import annotations

from pathlib import Path
import pytest

from families.higgs_audio_v2.convert_checkpoint import (
    TOKENIZER_REPO_ID,
    TOKENIZER_REVISION,
    prepare,
)


def test_prepare_stages_audio_tokenizer_symlink_from_offline_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    codec_dir = tmp_path / "codec"
    codec_dir.mkdir()
    (codec_dir / "config.json").write_text("{}", encoding="utf-8")

    def fake_snapshot(repo_id: str, *, revision: str, local_files_only: bool) -> str:
        assert (repo_id, revision, local_files_only) == (
            TOKENIZER_REPO_ID,
            TOKENIZER_REVISION,
            True,
        )
        return str(codec_dir)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    staged = prepare(model_dir, tmp_path / "staged")
    assert (staged / "config.json").is_symlink()
    assert (staged / "audio_tokenizer").is_symlink()
    assert (staged / "audio_tokenizer" / "config.json").is_file()
