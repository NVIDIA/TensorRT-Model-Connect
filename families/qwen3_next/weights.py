# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, mmap-backed access to BF16/FP8 safetensors without allocating the model."""

from contextlib import contextmanager
import json
import mmap
import os
from pathlib import Path
import struct

from .checkpoint_files import open_checkpoint_file


class Weights:
    def __init__(self, directory: Path):
        self.directory = directory.resolve(strict=True)
        with open_checkpoint_file(self.directory, "model.safetensors.index.json") as stream:
            index = json.load(stream)
        self.files = index["weight_map"]
        self.headers = {}
        self.consumed = set()

    def describe(self, name):
        filename = self.files[name]
        with open_checkpoint_file(self.directory, filename) as stream:
            return self._describe(name, filename, stream)

    def _describe(self, name, filename, stream):
        info = os.fstat(stream.fileno())
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        cached = self.headers.get(filename)
        if cached is None or cached[0] != identity:
            size = struct.unpack("<Q", stream.read(8))[0]
            if size > 100 * 1024 * 1024:
                raise ValueError("oversized safetensors header")
            cached = self.headers[filename] = (identity, 8 + size, json.loads(stream.read(size)))
        _, offset, header = cached
        entry = header[name]
        start, end = entry["data_offsets"]
        width = {"BF16": 2, "F32": 4, "F8_E4M3": 1}.get(entry["dtype"])
        if width is None:
            raise ValueError(f"unsupported checkpoint dtype for {name}: {entry['dtype']}")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f"invalid safetensors offsets for {name}")
        elements = 1
        for dimension in entry["shape"]:
            elements *= dimension
        if end - start != elements * width:
            raise ValueError(f"invalid safetensors range for {name}")
        if offset + end > info.st_size:
            raise ValueError(f"truncated checkpoint shard for {name}")
        return filename, offset + start, end - start, entry

    @contextmanager
    def view(self, name):
        filename = self.files[name]
        with open_checkpoint_file(self.directory, filename) as stream:
            _, start, size, _ = self._describe(name, filename, stream)
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                view = memoryview(mapping)[start : start + size]
                try:
                    self.consumed.add(name)
                    yield view
                finally:
                    view.release()

    def copy(self, name, stream):
        with self.view(name) as view:
            stream.write(view)

    def finish(self):
        missing = self.files.keys() - self.consumed
        if missing:
            raise ValueError(f"unmapped Qwen3Next checkpoint weights: {sorted(missing)[:10]}")
