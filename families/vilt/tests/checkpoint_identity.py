# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the exact local checkpoint inputs before claiming a pinned comparison."""

import hashlib
from pathlib import Path
import re


def verify_pinned_copy(candidate: Path, cached: Path) -> Path:
    def inputs(directory):
        return {
            p.relative_to(directory): p
            for p in directory.rglob("*")
            if p.is_file()
            and p.suffix in {".json", ".txt", ".bin", ".safetensors", ".model"}
            and ".cache" not in p.relative_to(directory).parts
        }

    expected, actual = inputs(cached), inputs(candidate)
    if not expected or actual.keys() != expected.keys():
        raise AssertionError("checkpoint inputs differ from the pinned cached snapshot")
    for name, source in expected.items():
        blob = source.resolve()
        if blob.parent.name != "blobs" or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", blob.name):
            raise AssertionError("pinned snapshot lacks a content-addressed cache identity")
        path = actual[name]
        digest = hashlib.sha256() if len(blob.name) == 64 else hashlib.sha1()
        if len(blob.name) == 40:
            digest.update(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != blob.name:
            raise AssertionError(f"checkpoint input differs from pinned content: {name}")
    return candidate
