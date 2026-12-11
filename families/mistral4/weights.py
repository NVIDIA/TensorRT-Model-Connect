# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain published BF16 values and expose lossless FP32 execution weights."""

from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open


class WeightReader:
    def __init__(self, directory, expected):
        self.directory = Path(directory)
        self.stack = ExitStack()
        self.expected = expected
        index = json.loads((self.directory / "model.safetensors.index.json").read_text())
        self.locations = index["weight_map"]
        self.files = {}
        for name in expected:
            if name not in self.locations:
                raise ValueError("mistral4 missing language weight: " + name)
            shard = self.locations[name]
            path = self.directory / shard
            if Path(shard).name != shard or not path.is_file():
                raise ValueError("mistral4 invalid indexed shard")
            if shard not in self.files:
                self.files[shard] = self.stack.enter_context(
                    safe_open(path, framework="pt", device="cpu")
                )
            tensor = self.files[shard].get_slice(name)
            if tensor.get_dtype() != "BF16" or tensor.get_shape() != expected[name]:
                raise ValueError(
                    "mistral4 requires the published BF16 language parameters: " + name
                )
        for name in set(self.locations) - set(expected):
            if name.startswith(("vision_tower.", "multi_modal_projector.")):
                continue
            if name.endswith(("_activation_scale", "_scale_inv")):
                base = name.removesuffix("_activation_scale").removesuffix("_scale_inv")
                if base in expected:
                    continue
            if name.endswith((".activation_scale", ".weight_scale_inv")):
                base = name.removesuffix(".activation_scale").removesuffix(".weight_scale_inv")
                if base + ".weight" in expected:
                    continue
            raise ValueError("mistral4 unexpected checkpoint tensor: " + name)

    def close(self):
        self.stack.close()

    def raw(self, name):
        return self.files[self.locations[name]].get_tensor(name)

    def assign(self, module, mapping):
        state = {name: self.raw(source).float() for name, source in mapping.items()}
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()

    def archive(self, writer, groups):
        result = {}
        for group, mapping in groups.items():
            entries = []
            for index, (name, source) in enumerate(mapping.items()):
                raw = (
                    self.raw(source)
                    .view(torch.uint16)
                    .numpy()
                    .reshape(-1)
                    .astype("<u2", copy=False)
                )
                section = "weights." + group + "." + str(index)
                with writer.open_section(section) as output:
                    for start in range(0, raw.size, 8 * 1024 * 1024):
                        chunk = raw[start : start + 8 * 1024 * 1024]
                        if np.any((chunk & 0x7F80) == 0x7F80):
                            raise ValueError("mistral4 nonfinite checkpoint weight: " + source)
                        output.write(memoryview(chunk))
                entries.append(
                    {"input": "w" + str(index), "section": section, "shape": self.expected[source]}
                )
            result[group] = entries
        return result
