# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

from families.dia.convert_checkpoint import DAC_REVISION, prepare


def test_dia_convert_checkpoint_links_audio_tokenizer_directory(tmp_path, monkeypatch):
    src = tmp_path / "dia_primary"
    src.mkdir()
    (src / "config.json").write_text("{}")
    codec = tmp_path / "dac_snapshot"
    codec.mkdir()
    (codec / "model.safetensors").write_text("x")

    seen: list[tuple[str, str, bool]] = []

    def fake_snapshot_download(*, repo_id: str, revision: str, local_files_only: bool = False):
        seen.append((repo_id, revision, local_files_only))
        return str(codec)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot_download))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    staged = prepare(src, tmp_path / "staged")
    assert staged == tmp_path / "staged"
    assert (staged / "config.json").is_symlink()
    assert (staged / "audio_tokenizer").is_dir()
    assert (staged / "audio_tokenizer" / "model.safetensors").is_file()
    assert seen == [("descript/dac_44khz", DAC_REVISION, False)]

    # If audio_tokenizer already exists beside primary, return primary unchanged.
    (src / "audio_tokenizer").mkdir()
    assert prepare(src, tmp_path / "staged2") == src
