# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned Higgs Audio v2 Tokenizer snapshot as ``audio_tokenizer/`` beside the checkpoint."""

from __future__ import annotations

from pathlib import Path

TOKENIZER_REPO_ID = "bosonai/higgs-audio-v2-tokenizer"
TOKENIZER_REVISION = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"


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
    for entry in model_dir.iterdir():
        link = destination / entry.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(entry.resolve())
    tokenizer_link = destination / "audio_tokenizer"
    if not tokenizer_link.exists() and not tokenizer_link.is_symlink():
        tokenizer_link.symlink_to(codec.resolve(), target_is_directory=True)
    return destination
