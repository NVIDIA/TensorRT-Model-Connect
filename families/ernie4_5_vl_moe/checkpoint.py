# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read and pack the BF16 expert banks in the original checkpoint layout."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExpertBank:
    gate_up: np.ndarray
    down: np.ndarray


def pack_expert_bank(
    read: Callable[[str], np.ndarray],
    prefix: str,
    first: int,
    size: int,
    width: int,
    middle: int,
) -> ExpertBank:
    """Pack one modality, retaining the original BF16 bit patterns for TensorRT."""
    gate_up = np.empty((size, 2 * middle, width), dtype=np.uint16)
    down = np.empty((size, width, middle), dtype=np.uint16)
    for local in range(size):
        key = f"{prefix}.{first + local}"
        for projection, target in (
            ("gate_proj", gate_up[local, :middle]),
            ("up_proj", gate_up[local, middle:]),
            ("down_proj", down[local]),
        ):
            name = f"{key}.{projection}.weight"
            tensor = read(name)
            if tensor.dtype != np.uint16 or tensor.shape != target.shape:
                raise ValueError(f"{name} must be BF16 with shape {target.shape}")
            np.copyto(target, tensor, casting="no")
    return ExpertBank(gate_up, down)
