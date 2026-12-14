# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native BF16 tensors from the original sharded PyTorch checkpoint."""

import re

import ml_dtypes
import numpy as np

from .config import read_json

BF16 = np.dtype(ml_dtypes.bfloat16)
_SHARD = re.compile(r"pytorch_model-([0-9]{5})-of-([0-9]{5})\.bin")


def expected_shapes(config):
    width, intermediate, head = config.width, config.intermediate, config.head_dim
    result = {
        "model.embed_tokens.weight": (config.vocab, width),
        "model.final_layernorm.weight": (width,),
        "model.final_layernorm.bias": (width,),
        "lm_head.weight": (config.vocab, width),
    }
    for index in range(config.layers):
        prefix = f"model.layers.{index}."
        for name, count in (
            ("input_layernorm", width),
            ("post_attention_layernorm", width),
            ("self_attn.q_layernorm", head),
            ("self_attn.k_layernorm", head),
        ):
            result[prefix + name + ".weight"] = (count,)
            result[prefix + name + ".bias"] = (count,)
        for name, outputs, inputs in (
            ("self_attn.query_key_value", width * 3, width),
            ("self_attn.dense", width, width),
            ("mlp.dense_h_to_4h", intermediate, width),
            ("mlp.dense_4h_to_h", width, intermediate),
        ):
            result[prefix + name + ".weight"] = (outputs, inputs)
            result[prefix + name + ".bias"] = (outputs,)
    return result


def read_index(path, shapes):
    assigned = read_json(path).get("weight_map")
    if not isinstance(assigned, dict) or assigned.keys() != shapes.keys():
        raise ValueError("Persimmon checkpoint index does not match the expected tensor inventory")
    filenames = set()
    for name in assigned.values():
        match = _SHARD.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            raise ValueError("Invalid Persimmon checkpoint shard name")
        number, total = map(int, match.groups())
        if not 1 <= number <= total <= len(shapes):
            raise ValueError("Invalid Persimmon checkpoint shard numbering")
        filenames.add(name)
    count = len(filenames)
    if filenames != {f"pytorch_model-{i:05d}-of-{count:05d}.bin" for i in range(1, count + 1)}:
        raise ValueError("Incomplete or inconsistent Persimmon shard numbering")
    return assigned


class PersimmonWeights:
    def __init__(self, root, config):
        import torch
        from packaging.version import Version

        if Version(torch.__version__) < Version("2.6"):
            raise RuntimeError("Persimmon requires PyTorch 2.6 or newer for weights-only loading")
        shapes = expected_shapes(config)
        assigned = read_index(root / "pytorch_model.bin.index.json", shapes)
        self._tensors = {}
        for filename in sorted(set(assigned.values())):
            shard = torch.load(root / filename, map_location="cpu", weights_only=True, mmap=True)
            keys = {key for key, name in assigned.items() if name == filename}
            if not isinstance(shard, dict) or shard.keys() != keys:
                raise ValueError(
                    f"Persimmon shard tensor inventory differs from the index: {filename}"
                )
            for key, tensor in shard.items():
                if (
                    type(tensor) is not torch.Tensor
                    or tensor.device.type != "cpu"
                    or tensor.dtype != torch.bfloat16
                    or tensor.shape != shapes[key]
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"Persimmon tensor {key} must be contiguous CPU BF16: {shapes[key]}"
                    )
            self._tensors.update(shard)

    def __getitem__(self, key):
        import torch

        return self._tensors[key].view(torch.uint16).numpy().view(BF16)
