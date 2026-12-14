# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the checkpoint's affine UINT4 matrices and rank-32 residuals."""

from contextlib import ExitStack
import json
from pathlib import Path
import torch
from safetensors import safe_open


def reconstruct(packed, scale, zero, up, down, shape):
    """Adjacent low/high nibbles, group affine transform, then low-rank sum."""
    rows, columns = shape
    if packed.dtype != torch.uint8 or packed.numel() * 2 != rows * columns:
        raise ValueError("chrono_sdnq invalid packed UINT4 matrix")
    if (
        scale.ndim != 3
        or scale.shape[0] != rows
        or scale.shape[2] != 1
        or zero.shape != scale.shape
    ):
        raise ValueError("chrono_sdnq invalid group affine parameters")
    if columns % scale.shape[1] or up.shape[0] != rows or down.shape != (up.shape[1], columns):
        raise ValueError("chrono_sdnq invalid group or residual geometry")
    integers = torch.empty(rows * columns, device=packed.device, dtype=torch.float32)
    integers[0::2] = packed.reshape(-1).bitwise_and(15).float()
    integers[1::2] = packed.reshape(-1).bitwise_right_shift(4).float()
    grouped = integers.reshape(rows, scale.shape[1], -1)
    affine = torch.addcmul(zero.float(), grouped, scale.float()).reshape(rows, columns)
    return torch.addmm(affine, up.float(), down.float())


class WeightReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.stack = ExitStack()
        self.files = {}
        self.locations = {}
        self.used = set()
        for path in sorted(self.directory.glob("*.safetensors")):
            file = self.stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            self.files[path.name] = file
            for name in file.keys():
                if name in self.locations:
                    raise ValueError("chrono_sdnq duplicate checkpoint tensor: " + name)
                self.locations[name] = path.name
        if not self.locations:
            raise ValueError("chrono_sdnq requires safetensors weights")

    def close(self):
        self.stack.close()

    def raw(self, name):
        if name not in self.locations:
            raise ValueError("chrono_sdnq missing checkpoint tensor: " + name)
        self.used.add(name)
        return self.files[self.locations[name]].get_tensor(name)

    def load(self, module, *, shared_embedding=False):
        state = {}
        converted = {}
        for name, expected in module.state_dict().items():
            source = (
                "shared.weight"
                if shared_embedding and name == "encoder.embed_tokens.weight"
                else name
            )
            if source in converted:
                if tuple(converted[source].shape) != tuple(expected.shape):
                    raise ValueError("chrono_sdnq wrong shared tensor shape: " + name)
                state[name] = converted[source]
                continue
            tensor = self.raw(source)
            if tensor.dtype == torch.uint8:
                if not name.endswith(".weight") or expected.ndim != 2:
                    raise ValueError("chrono_sdnq only supports packed linear matrices")
                prefix = source.removesuffix(".weight")
                affine = [
                    self.raw(prefix + suffix)
                    for suffix in (".scale", ".zero_point", ".svd_up", ".svd_down")
                ]
                if (
                    affine[0].shape != (expected.shape[0], expected.shape[1] // 128, 1)
                    or affine[2].shape[1] != 32
                ):
                    raise ValueError("chrono_sdnq requires group-128 UINT4 and rank-32 residuals")
                # Evaluate the reconstruction on the same build device as the
                # original FP32 reference, then retain ordinary CPU weights.
                with torch.no_grad():
                    tensor = reconstruct(
                        tensor.cuda(), *(value.cuda() for value in affine), tuple(expected.shape)
                    ).cpu()
            else:
                if not tensor.is_floating_point():
                    raise ValueError("chrono_sdnq unexpected non-floating parameter")
                tensor = tensor.float()
            if tuple(tensor.shape) != tuple(expected.shape):
                raise ValueError("chrono_sdnq wrong tensor shape: " + name)
            if not torch.isfinite(tensor).all():
                raise ValueError("chrono_sdnq nonfinite checkpoint tensor: " + name)
            state[name] = tensor
            converted[source] = tensor
        unused = set(self.locations) - self.used
        if unused:
            raise ValueError("chrono_sdnq unused checkpoint tensors: " + ", ".join(sorted(unused)))
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()


def load_component(directory, constructor, config_constructor=None, *, shared_embedding=False):
    """Create the declared topology on meta and assign every published weight."""
    from accelerate import init_empty_weights

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    quantization = config.pop("quantization_config", None)
    if quantization:
        if (
            quantization.get("quant_method") != "sdnq"
            or quantization.get("weights_dtype") != "uint4"
            or quantization.get("svd_rank") != 32
            or quantization.get("use_quantized_matmul")
        ):
            raise NotImplementedError(
                "chrono_sdnq requires its published UINT4/SVD checkpoint format"
            )
    with init_empty_weights():
        module = (
            constructor(config_constructor.from_dict(config))
            if config_constructor
            else constructor.from_config(config)
        )
    reader = WeightReader(directory)
    try:
        return reader.load(module, shared_embedding=shared_embedding)
    finally:
        reader.close()
