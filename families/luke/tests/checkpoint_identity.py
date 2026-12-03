# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the exact local checkpoint inputs before claiming a pinned comparison."""

from pathlib import Path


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
    # The offline asset boundary supplies the trusted pinned snapshot. Compare
    # every input byte, including verified local copies, without hashing family
    # sources, plans, or bundles.
    for name, source in expected.items():
        path = actual[name]
        if path.stat().st_size != source.stat().st_size:
            raise AssertionError(f"checkpoint input differs from pinned content: {name}")
        with path.open("rb") as candidate_stream, source.open("rb") as pinned_stream:
            while True:
                chunk = pinned_stream.read(1024 * 1024)
                if candidate_stream.read(len(chunk)) != chunk:
                    raise AssertionError(f"checkpoint input differs from pinned content: {name}")
                if not chunk:
                    break
    return candidate
