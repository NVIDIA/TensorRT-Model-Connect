# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the prior linked by the Kandinsky 2.1 decoder checkpoint."""

from pathlib import Path


PRIOR_REPO_ID = "kandinsky-community/kandinsky-2-1-prior"
PRIOR_REVISION = "b726af62d69111bbf62b5d71bb9d90d9867fbce4"
PRIOR_FILES = (
    "image_encoder/config.json",
    "image_encoder/model.safetensors",
    "image_processor/preprocessor_config.json",
    "model_index.json",
    "prior/config.json",
    "prior/diffusion_pytorch_model.safetensors",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
)


def resolve_prior() -> Path:
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(PRIOR_REPO_ID, revision=PRIOR_REVISION, local_files_only=True))
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and all((cached / name).is_file() for name in PRIOR_FILES):
        return cached
    if constants.HF_HUB_OFFLINE:
        raise FileNotFoundError(
            f"Could not resolve the complete Kandinsky 2.1 prior {PRIOR_REPO_ID} @ {PRIOR_REVISION}"
        )
    return Path(snapshot_download(PRIOR_REPO_ID, revision=PRIOR_REVISION, allow_patterns=list(PRIOR_FILES)))
