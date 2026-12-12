# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate tensor shapes and preserve the checkpoint's storage precision."""

import ml_dtypes
from safetensors import safe_open


class Weights:
    def __init__(self, path, *, bf16):
        self._handle = safe_open(path, framework="pt", device="cpu")
        self._dtype = "BF16" if bf16 else "F32"

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    def __getitem__(self, item):
        name, shape = item
        value = self._handle.get_slice(name)
        if tuple(value.get_shape()) != shape or value.get_dtype() != self._dtype:
            raise ValueError(f"OmniGen expected {name} to be {self._dtype} {shape}")
        tensor = self._handle.get_tensor(name)
        if self._dtype == "BF16":
            import torch

            return tensor.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return tensor.numpy()
