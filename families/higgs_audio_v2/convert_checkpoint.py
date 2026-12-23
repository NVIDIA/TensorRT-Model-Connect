# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned Higgs Audio v2 Tokenizer snapshot as ``audio_tokenizer/`` beside the checkpoint."""

from __future__ import annotations

from pathlib import Path

TOKENIZER_REPO_ID = "bosonai/higgs-audio-v2-tokenizer"
TOKENIZER_REVISION = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"


def _sync_symlink(link: Path, target: Path, *, is_dir: bool = False) -> None:
    resolved = target.resolve()
    if link.is_symlink():
        if link.resolve() == resolved:
            return
        link.unlink()
    elif link.exists():
        return
    link.symlink_to(resolved, target_is_directory=is_dir)


def prepare(model_dir: Path, destination: Path) -> Path:
    model_dir = Path(model_dir)
    if (model_dir / "audio_tokenizer").is_dir():
        return model_dir
    from huggingface_hub import snapshot_download

    codec = Path(
        snapshot_download(
            repo_id=TOKENIZER_REPO_ID,
            revision=TOKENIZER_REVISION,
            local_files_only=True,
        )
    )
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    expected_names = {entry.name for entry in model_dir.iterdir()} | {"audio_tokenizer"}
    for existing in destination.iterdir():
        if existing.name not in expected_names and existing.is_symlink():
            existing.unlink()
    for entry in model_dir.iterdir():
        _sync_symlink(destination / entry.name, entry, is_dir=entry.is_dir())
    _sync_symlink(destination / "audio_tokenizer", codec, is_dir=True)
    return destination
