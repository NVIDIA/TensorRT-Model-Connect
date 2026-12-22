# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Open Qwen3-Next checkpoint assets within the checkout or its Hub cache."""

from contextlib import ExitStack
import os
from pathlib import Path
import re
import stat


_HUB_REVISION = re.compile(r"[0-9a-f]{40}")
_BLOB_DIGEST = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _open_regular(path: Path):
    # Bind each directory before opening the next component, including after
    # path resolution. A symlink swapped in later must not redirect the open.
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        directory = os.open(path.anchor, directory_flags)
        stack.callback(os.close, directory)
        for component in path.parts[1:-1]:
            directory = os.open(component, directory_flags, dir_fd=directory)
            stack.callback(os.close, directory)
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Qwen3-Next checkpoint asset is not a regular file: {path.name!r}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _link_target(path: Path) -> Path:
    return Path(os.path.abspath(path.parent / path.readlink()))


def _in_hub_cache(root: Path, candidate: Path, target: Path) -> bool:
    repo = root.parent.parent
    if (
        root.parent.name != "snapshots"
        or not repo.name.startswith("models--")
        or not _HUB_REVISION.fullmatch(root.name)
        or not candidate.is_symlink()
        or not candidate.parent.resolve().is_relative_to(root)
    ):
        return False
    blob = _link_target(candidate)
    if (
        blob.parent != repo / "blobs"
        or blob.parent.is_symlink()
        or not _BLOB_DIGEST.fullmatch(blob.name)
    ):
        return False
    if target == blob:
        return True
    # Hub shared Xet blobs are reached through the same repository blob.
    shared = repo.parent / "blobs"
    if (
        not blob.is_symlink()
        or _link_target(blob) != target
        or target.parent.parent != shared
        or len(target.name) != 64
        or not _BLOB_DIGEST.fullmatch(target.name)
        or target.parent.name != target.name[:2]
    ):
        return False
    try:
        with _open_regular(shared / ".huggingface-shared-blobs") as marker:
            return marker.read(3) == b"1\n"
    except OSError:
        return False


def open_checkpoint_file(root: Path, name: str):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError(f"Invalid Qwen3-Next checkpoint path: {name!r}")
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid Qwen3-Next checkpoint path: {name!r}")
    root = root.resolve(strict=True)
    candidate = root / relative
    target = candidate.resolve(strict=True)
    if not target.is_relative_to(root) and not _in_hub_cache(root, candidate, target):
        raise ValueError(f"Qwen3-Next checkpoint asset escapes its directory: {name!r}")
    return _open_regular(target)
