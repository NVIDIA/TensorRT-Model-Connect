# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load weight tensors from the published DiT Base PyTorch state dict."""

from pathlib import Path

import numpy as np
from packaging.version import Version

from .config import Config


def load_weights(directory: Path, config: Config) -> dict[str, np.ndarray]:
    import torch

    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("BEiT binary checkpoints require torch 2.10.0 or newer")
    path = directory / "pytorch_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path} must contain a tensor state dict")
    shapes = config.weight_shapes()
    if state.keys() != shapes.keys():
        missing = sorted(shapes.keys() - state.keys())
        unexpected = sorted(map(str, state.keys() - shapes.keys()))
        raise ValueError(
            f"BEiT checkpoint tensor names differ: missing={missing}, unexpected={unexpected}"
        )

    weights = {}
    for name, shape in shapes.items():
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
        ):
            raise ValueError(f"BEiT tensor {name} must be dense FP32 with shape {shape}")
        array = tensor.detach().contiguous().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"BEiT tensor {name} contains a nonfinite value")
        weights[name] = array
    return weights
