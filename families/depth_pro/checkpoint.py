# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and validate DepthPro's safetensors parameters."""

import numpy as np


def load_weight(checkpoint, name, shape):
    metadata = checkpoint.get_slice(name)
    if metadata.get_dtype() not in ("F16", "F32") or tuple(metadata.get_shape()) != shape:
        raise ValueError(f"Invalid DepthPro tensor {name}: expected F16 or F32 of shape {shape}")
    value = np.ascontiguousarray(checkpoint.get_tensor(name), dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError(f"Invalid DepthPro tensor {name}: non-finite weight")
    return value
