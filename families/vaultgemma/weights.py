# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read unsharded VaultGemma weights without changing their BF16 encoding."""


def load_weights(directory, shapes):
    import torch
    from safetensors import safe_open

    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as reader:
        if set(reader.keys()) != shapes.keys():
            raise ValueError(
                "VaultGemma checkpoint tensor inventory differs from the expected layout"
            )
        result = {}
        for name, shape in shapes.items():
            tensor = reader.get_slice(name)
            if tensor.get_dtype() != "BF16" or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"VaultGemma tensor {name} must be BF16 with shape {shape}")
            result[name] = reader.get_tensor(name).view(torch.uint16).numpy()
        return result
