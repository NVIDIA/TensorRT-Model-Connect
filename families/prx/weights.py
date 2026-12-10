# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read tensors from a component file or the encoder's shard index."""

from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open


class Weights:
    def __init__(self, stack: ExitStack, directory: Path, filename: str):
        index = directory / f"{filename}.index.json"
        if index.is_file():
            with index.open(encoding="utf-8") as handle:
                self._index = json.load(handle)["weight_map"]
            names = set(self._index.values())
        else:
            self._index = None
            names = {filename}
        self._sources = {}
        for name in sorted(names):
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError("Invalid PRX checkpoint shard name")
            self._sources[name] = stack.enter_context(safe_open(directory / name, framework="np"))
        if self._index is None:
            self._index = dict.fromkeys(self._sources[filename].keys(), filename)

    def __contains__(self, name):
        return name in self._index

    def __getitem__(self, name):
        source = self._sources[self._index[name]]
        info = source.get_slice(name)
        if info.get_dtype() not in ("BF16", "F32"):
            raise ValueError(f"PRX weight {name} must be BF16 or F32")
        return source.get_tensor(name)
