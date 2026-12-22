# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned Descript Audio Codec snapshot as ``audio_tokenizer/`` beside Dia's checkpoint."""

from __future__ import annotations

import os
from pathlib import Path

DAC_REPO_ID = "descript/dac_44khz"
DAC_REVISION = "c1bc521685adf9cfe247bc39a5ca58917eda1ac4"


def prepare(model_dir: Path, destination: Path) -> Path:
    model_dir = Path(model_dir)
    if (model_dir / "audio_tokenizer").is_dir():
        return model_dir
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    codec = Path(snapshot_download(repo_id=DAC_REPO_ID, revision=DAC_REVISION, local_files_only=offline))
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
