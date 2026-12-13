# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
import struct
import tempfile
from collections.abc import Callable
from pathlib import Path


def resolve_checkpoint(
    manifest,
    local_override,
    snapshot_download: Callable | None,
    staged_checkpoints=(),
    overlay_root: Path | None = None,
):
    if local_override:
        root, revision = Path(local_override), None
    else:
        root = None
        revision = None
        for checkpoint in staged_checkpoints:
            if (
                checkpoint.get("family") == "voice_isolator"
                and checkpoint.get("repo_id") == manifest["hf_id"]
                and checkpoint.get("requested_revision") == manifest["hf_revision"]
            ):
                root = Path(checkpoint["path"])
                revision = checkpoint["resolved_revision"]
                break

        if root is None:
            if snapshot_download is None:
                raise ValueError("the pinned Voice Isolator checkpoint was not staged")
            revision = manifest["hf_revision"]
            root = Path(snapshot_download(manifest["hf_id"], revision=revision, local_files_only=True))

    config_source = manifest.get("checkpoint_config")
    if config_source is not None:
        if overlay_root is None:
            raise ValueError("checkpoint_config requires a family-owned overlay directory")
        root = materialize_checkpoint_config(
            root, config_source, overlay_root, pinned_cache=revision is not None
        )
    return Path(root), revision


def materialize_checkpoint_config(
    snapshot: Path,
    config_source: dict[str, str],
    overlay_root: Path,
    *,
    pinned_cache: bool,
) -> Path:
    if set(config_source) != {"safetensors_file", "metadata_key"}:
        raise ValueError("checkpoint_config requires safetensors_file and metadata_key")
    safetensors_file = config_source["safetensors_file"]
    metadata_key = config_source["metadata_key"]
    if not isinstance(safetensors_file, str) or not all(
        re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."}
        for part in safetensors_file.split("/")
    ):
        raise ValueError("invalid checkpoint_config safetensors_file")
    if not isinstance(metadata_key, str) or not metadata_key:
        raise ValueError("checkpoint_config metadata_key must be a non-empty string")
    if (snapshot / "config.json").is_file():
        return snapshot

    source = snapshot / safetensors_file
    resolved_source = source.resolve()
    snapshot_root = snapshot.resolve()
    blob_root = snapshot_root.parent.parent / "blobs"
    if pinned_cache and not _is_snapshot_file(resolved_source, source, snapshot_root, blob_root):
        raise ValueError("checkpoint config source is outside the pinned snapshot cache")
    try:
        with resolved_source.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("checkpoint safetensors header is truncated")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= 16 * 1024 * 1024:
                raise ValueError("checkpoint safetensors header size is invalid")
            header_bytes = stream.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError("checkpoint safetensors header is truncated")
        config = json.loads(json.loads(header_bytes)["__metadata__"][metadata_key])
        if not isinstance(config, dict):
            raise ValueError("embedded checkpoint config must be a JSON object")
    except ValueError:
        raise
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"checkpoint has no valid embedded {metadata_key} config") from error

    overlay_root.mkdir(parents=True, exist_ok=True)
    overlay = Path(tempfile.mkdtemp(prefix="voice-isolator-", dir=overlay_root))
    for item in snapshot.rglob("*"):
        if not item.is_file():
            continue
        resolved_item = item.resolve()
        if pinned_cache and not _is_snapshot_file(resolved_item, item, snapshot_root, blob_root):
            raise ValueError("checkpoint file is outside the pinned snapshot cache")
        target = overlay / item.relative_to(snapshot)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.symlink_to(resolved_item)
        except OSError:
            if not hasattr(target, "hardlink_to"):
                raise
            target.hardlink_to(resolved_item)
    (overlay / "config.json").write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    return overlay


def _is_snapshot_file(resolved: Path, source: Path, snapshot_root: Path, blob_root: Path) -> bool:
    try:
        resolved.relative_to(snapshot_root)
        return True
    except ValueError:
        try:
            return source.is_symlink() and not blob_root.is_symlink() and resolved.is_relative_to(
                blob_root.resolve()
            )
        except ValueError:
            return False
