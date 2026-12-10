# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from pathlib import Path


def resolve_checkpoint(
    manifest,
    local_override,
    snapshot_download: Callable | None,
    staged_checkpoints=(),
):
    if local_override:
        return Path(local_override), None

    for checkpoint in staged_checkpoints:
        if (
            checkpoint.get("family") == "voice_isolator"
            and checkpoint.get("repo_id") == manifest["hf_id"]
            and checkpoint.get("requested_revision") == manifest["hf_revision"]
        ):
            return Path(checkpoint["path"]), checkpoint["resolved_revision"]

    revision = manifest["hf_revision"]
    root = snapshot_download(manifest["hf_id"], revision=revision, local_files_only=True)
    return Path(root), revision
