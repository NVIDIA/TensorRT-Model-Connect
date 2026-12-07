# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from pathlib import Path


def resolve_checkpoint(manifest, local_override, snapshot_download: Callable | None):
    if local_override:
        return Path(local_override), None

    revision = manifest["hf_revision"]
    root = snapshot_download(
        manifest["hf_id"], revision=revision, local_files_only=True
    )
    return Path(root), revision
