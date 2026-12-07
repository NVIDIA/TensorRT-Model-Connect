# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read only the BF16 tensors consumed by a component's strongly typed graph."""

from contextlib import ExitStack
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open


class Weights:
    def __init__(self, directory: Path, stack: ExitStack):
        self._files = {}
        shards = sorted(directory.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no safetensors in {directory}")
        for shard in shards:
            reader = stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
            for key in reader.keys():
                if key in self._files:
                    raise ValueError(f"duplicate tensor {key}")
                self._files[key] = reader

    def __getitem__(self, request: tuple[str, tuple[int, ...]]) -> np.ndarray:
        import torch

        name, shape = request
        reader = self._files[name]
        tensor_slice = reader.get_slice(name)
        if tuple(tensor_slice.get_shape()) != shape or tensor_slice.get_dtype() != "BF16":
            raise ValueError(f"expected {name} to be BF16 with shape {shape}")
        return reader.get_tensor(name).view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
