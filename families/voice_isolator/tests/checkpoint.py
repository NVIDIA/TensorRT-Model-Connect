# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import struct
from collections.abc import Callable
from pathlib import Path


def prepare_staged_checkpoint(snapshot: Path, destination: Path) -> Path:
    if (snapshot / "config.json").is_file():
        return snapshot

    with (snapshot / "denoiser.safetensors").open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("checkpoint has no safetensors header")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 0 < header_size <= 16 * 1024 * 1024:
            raise ValueError("checkpoint safetensors header size is invalid")
        header = json.loads(stream.read(header_size))
    try:
        config = json.loads(header["__metadata__"]["config"])
    except (KeyError, TypeError) as error:
        raise ValueError("checkpoint has no embedded model configuration") from error
    from families.voice_isolator.config import validate_config

    validate_config(config)

    if destination.exists():
        shutil.rmtree(destination)
    for source in snapshot.rglob("*"):
        if not source.is_file():
            continue
        target = destination / source.relative_to(snapshot)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source.resolve())
    (destination / "config.json").write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    return destination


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
