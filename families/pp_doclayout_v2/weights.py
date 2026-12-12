# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate checkpoint structure before reading dense engine weights."""

from .weight_shapes import CHECKPOINT_SHAPES


def validate_tensor_schema(observed):
    missing = sorted(CHECKPOINT_SHAPES.keys() - observed.keys())
    unexpected = sorted(observed.keys() - CHECKPOINT_SHAPES.keys())
    if missing or unexpected:
        raise ValueError(
            f"pp_doclayout_v2 checkpoint tensor names differ: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    for name, expected_shape in CHECKPOINT_SHAPES.items():
        dtype, shape = observed[name]
        if dtype != "F32" or tuple(shape) != expected_shape:
            raise ValueError(
                f"pp_doclayout_v2 tensor {name}: expected F32 {expected_shape}, found {dtype} {shape}"
            )


def load_weights(path):
    import numpy as np
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as reader:
        observed = {}
        for name in reader.keys():
            tensor = reader.get_slice(name)
            observed[name] = (tensor.get_dtype(), tensor.get_shape())
        validate_tensor_schema(observed)
        weights = {}
        for name in CHECKPOINT_SHAPES:
            value = reader.get_tensor(name)
            if not np.isfinite(value).all():
                raise ValueError(f"pp_doclayout_v2 tensor {name} contains a non-finite value")
            weights[name] = value
    return weights
