# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned access to the pinned safetensors checkpoint."""

from pathlib import Path
import numpy as np
import ml_dtypes  # noqa: F401 -- safetensors NumPy BF16 registration
from safetensors import safe_open


class WeightDict(dict):
    """Logical tensor names used by the owned TensorRT graphs."""


def _open_safetensors(root):
    return safe_open(str(Path(root) / "model.safetensors"), framework="numpy")


def _has_tensor(reader, name):
    return name in reader.keys()


def _load_tensor(reader, name):
    value = np.ascontiguousarray(reader.get_tensor(name), dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError("sam3_lite_text nonfinite checkpoint tensor " + name)
    return value
