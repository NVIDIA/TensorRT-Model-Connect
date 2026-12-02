# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


# Use the protected Hub archives even when the snapshot directories are shared.
_CORPUS_FILES = ("tokenizers/punkt_tab.zip", "corpora/wordnet.zip")
_MAX_CORPUS_FILE_BYTES = 16 * 1024 * 1024


def _hub_blob(entry, resolved, snapshot):
    if snapshot.parent.name != "snapshots" or not entry.is_symlink():
        return False
    repo_cache = snapshot.parents[1]
    model_blobs = repo_cache / "blobs"
    link = Path(os.path.abspath(entry.parent / entry.readlink()))
    # The Hub may deduplicate a model blob into the shared blob store.
    return link.parent == model_blobs and (
        resolved.parent == model_blobs or resolved.is_relative_to(repo_cache.parent / "blobs")
    )


@contextmanager
def private_corpus(source):
    snapshot = source.parents[1].resolve(strict=True)
    owner = snapshot.stat().st_uid
    source_root = snapshot / "blocklist" / "nltk_data"
    with TemporaryDirectory(prefix="cosmos-reference-nltk-") as directory:
        root = Path(directory)
        for filename in _CORPUS_FILES:
            relative = Path(filename)
            entry = source_root / relative
            resolved = entry.resolve(strict=True)
            if not resolved.is_relative_to(source_root) and not _hub_blob(
                entry, resolved, snapshot
            ):
                raise ValueError(f"Corpus file escapes the guardrail snapshot: {filename}")
            fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Corpus file is not a regular file: {filename}")
                if info.st_uid != owner or info.st_mode & 0o022:
                    raise ValueError(f"Corpus archive is writable by other accounts: {filename}")
                data = file.read(_MAX_CORPUS_FILE_BYTES + 1)
            if len(data) > _MAX_CORPUS_FILE_BYTES:
                raise ValueError(f"Corpus file is too large: {filename}")
            parent = root
            for part in relative.parent.parts:
                parent = parent / part
                parent.mkdir(mode=0o700, exist_ok=True)
            target = parent / relative.name
            target.touch(mode=0o600, exist_ok=False)
            target.write_bytes(data)
        yield root


@contextmanager
def guardrail_corpus(checker_module, source, monkeypatch):
    import nltk

    with private_corpus(source) as staged, monkeypatch.context() as patch:

        def materialize(path):
            if path != source:
                raise ValueError("Unexpected reference guardrail corpus path")
            return staged

        # Blocklist adds the verified private corpus to this scoped search path.
        patch.setattr(nltk.data, "path", [])
        patch.setattr(checker_module, "_materialize_nltk_data", materialize)
        yield
