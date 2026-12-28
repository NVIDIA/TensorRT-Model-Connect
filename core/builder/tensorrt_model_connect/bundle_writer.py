# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal streaming writer for model-family bundles."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from . import provenance


BUNDLE_MAGIC = b"BUNDLE\x01\x00"
_FORMAT = 1
_MAX_UINT64 = (1 << 64) - 1
_MAX_HEADER_SIZE = 100 * 1024 * 1024
_ID = re.compile(r"[a-z][a-z0-9_]*\Z")


def _validate_id(field: str, value: object) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError(
            f"{field} must be a lowercase identifier containing only "
            "letters, digits, and underscores"
        )
    return value


def _validate_nonempty_string(field: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


class BundleWriter:
    """Stage named sections and atomically publish one bundle."""

    def __init__(self, destination: str | Path) -> None:
        raw = Path(destination).absolute()
        if not raw.parent.is_dir():
            raise FileNotFoundError(
                f"bundle output directory does not exist: {raw.parent}"
            )
        self._destination = (
            raw.parent.resolve(strict=True) / raw.name
            if raw.name not in ("", ".", "..")
            else raw.resolve(strict=True)
        )
        self._header: dict[str, Any] | None = None
        self._sections: list[tuple[str, Path]] = []
        self._section_names: set[str] = set()
        self._staging_dir: Path | None = None
        self._open_sections = 0
        self._failed_section = False
        self._finished = False
        self._aborted = False
        self._build_request: Any = None
        self._expected_header: dict[str, str] | None = None

    def _ensure_writable(self) -> None:
        if self._finished:
            raise RuntimeError("bundle is already finished")
        if self._aborted:
            raise RuntimeError("bundle is aborted")

    def _ensure_staging_dir(self) -> Path:
        if self._staging_dir is None:
            directory = tempfile.mkdtemp(
                prefix=f".{self._destination.name}.sections.",
                dir=self._destination.parent,
            )
            self._staging_dir = Path(directory)
        return self._staging_dir

    def _cleanup_staging(self) -> None:
        if self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)
            self._staging_dir = None

    def set_header(self, *, family: str, task: str, backend: str) -> None:
        """Set the complete shared header exactly once."""

        self._ensure_writable()
        if self._header is not None:
            raise RuntimeError("bundle header is already set")
        self._header = {
            "format": _FORMAT,
            "family": _validate_id("family", family),
            "task": _validate_id("task", task),
            "backend": _validate_id("backend", backend),
        }

    def record_build(self, request: Any) -> None:
        """Describe this bundle's build request in the core provenance section.

        ``finish`` writes the description; bundles without a recorded request
        carry no provenance section.
        """

        self._ensure_writable()
        if self._expected_header is not None:
            raise RuntimeError(
                "bundle provenance is managed by build(); do not call writer.record_build()"
            )
        self._build_request = request

    def _expect_header(self, *, family: str, task: str, backend: str) -> None:
        self._ensure_writable()
        self._expected_header = {"family": family, "task": task, "backend": backend}

    def _validate_external_header(self) -> None:
        expected = self._expected_header
        if expected is None:
            return
        if self._header is None:
            raise RuntimeError("bundle header is not set")
        for field, expected_value in expected.items():
            actual_value = self._header[field]
            if actual_value != expected_value:
                raise ValueError(
                    f"bundle header mismatch for {field}: expected {expected_value!r}, "
                    f"got {actual_value!r}"
                )
        self._expected_header = None

    @contextmanager
    def open_section(self, name: str) -> Iterator[BinaryIO]:
        """Open one file-backed section for incremental binary writes."""

        self._ensure_writable()
        name = _validate_nonempty_string("section name", name)
        if name.startswith(provenance.CORE_SECTION_PREFIX):
            raise ValueError(
                f"section names starting with {provenance.CORE_SECTION_PREFIX!r} "
                "are reserved for the core"
            )
        with self._stage_section(name) as section:
            yield section

    @contextmanager
    def _stage_section(self, name: str) -> Iterator[BinaryIO]:
        self._ensure_writable()
        if name in self._section_names:
            raise ValueError(f"duplicate bundle section name: {name!r}")

        section_path = self._ensure_staging_dir() / f"section-{len(self._sections)}"
        self._section_names.add(name)
        self._sections.append((name, section_path))
        self._open_sections += 1
        try:
            with section_path.open("xb") as section:
                yield section
        except BaseException:
            self._failed_section = True
            raise
        finally:
            self._open_sections -= 1

    def add_bytes(self, name: str, data: bytes | memoryview) -> None:
        """Add a complete in-memory binary section.

        A memoryview (for example over a serialized TensorRT plan) is written without copying it first.
        """

        if not isinstance(data, (bytes, memoryview)):
            raise TypeError("section data must be bytes or a memoryview")
        with self.open_section(name) as section:
            section.write(data)

    def add_json(self, name: str, value: Any) -> None:
        """Encode a value as UTF-8 JSON in one section."""

        data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.add_bytes(name, data)

    def finish(self) -> None:
        """Atomically publish staged sections.

        A publication failure aborts the writer. Callers must abort on errors
        while preparing the section table or staging provenance.
        """

        self._ensure_writable()
        if self._header is None:
            raise RuntimeError("bundle header is not set")
        if self._open_sections:
            raise RuntimeError("cannot finish while a section is open")
        if self._failed_section:
            raise RuntimeError("cannot finish after a section write failed")
        if self._expected_header is not None:
            raise RuntimeError("bundle publication is managed by build(); do not call writer.finish()")
        if self._build_request is not None:
            record = provenance.collect(self._build_request)
            with self._stage_section(provenance.PROVENANCE_SECTION) as section:
                section.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
                )
            self._build_request = None

        section_table: dict[str, dict[str, int]] = {}
        offset = 0
        for name, path in self._sections:
            length = path.stat().st_size
            if length > _MAX_UINT64 - offset:
                raise OverflowError("bundle section table exceeds uint64 range")
            section_table[name] = {"offset": offset, "length": length}
            offset += length

        header = {**self._header, "sections": section_table}
        header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(header_bytes) > _MAX_HEADER_SIZE:
            raise ValueError("bundle header exceeds the 100 MiB runtime limit")

        temporary_path: Path | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{self._destination.name}.",
                suffix=".tmp",
                dir=self._destination.parent,
            )
            temporary_path = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as output:
                output.write(BUNDLE_MAGIC)
                output.write(struct.pack("<Q", len(header_bytes)))
                output.write(header_bytes)
                for _, section_path in self._sections:
                    with section_path.open("rb") as section:
                        shutil.copyfileobj(section, output)
                    section_path.unlink()
            os.replace(temporary_path, self._destination)
            temporary_path = None
        except BaseException:
            self.abort()
            raise
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        self._finished = True
        self._cleanup_staging()

    def abort(self) -> None:
        """Discard staged data without changing the destination."""

        if self._finished or self._aborted:
            return
        self._aborted = True
        self._cleanup_staging()
