# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass

PRECISIONS = ("fp16", "fp32")


def load_config(path):
    def unique_fields(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"nystromformer config has a duplicate key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def _positive_int(config, key, default=None):
    value = config.get(key, default)
    if type(value) is not int or value <= 0:
        raise ValueError(f"nystromformer {key} must be a positive integer")
    return value


@dataclass(frozen=True)
class Config:
    width: int
    vocabulary: int
    heads: int
    layers: int
    intermediate: int
    position_table_rows: int
    max_length: int
    convolution: int
    epsilon: float

    @property
    def head_size(self):
        return self.width // self.heads

    @classmethod
    def parse(cls, metadata, max_length):
        if metadata.get("model_type") != "nystromformer" or metadata.get("architectures") != [
            "NystromformerForMaskedLM"
        ]:
            raise ValueError("nystromformer requires NystromformerForMaskedLM checkpoint weights")
        if _positive_int(metadata, "segment_means_seq_len", 64) != _positive_int(
            metadata, "num_landmarks", 64
        ):
            raise ValueError(
                "nystromformer supports the checkpoint's full attention, with equal landmark and segment counts"
            )
        if metadata.get("hidden_act", "gelu_new") != "gelu_new":
            raise ValueError("nystromformer hidden_act must be gelu_new")
        width = _positive_int(metadata, "hidden_size", 768)
        heads = _positive_int(metadata, "num_attention_heads", 12)
        if width % heads:
            raise ValueError("nystromformer hidden_size must be divisible by num_attention_heads")
        positions = _positive_int(metadata, "max_position_embeddings", 510)
        max_length = positions if max_length is None else max_length
        if type(max_length) is not int or not 2 <= max_length <= positions:
            raise ValueError(f"nystromformer max_sequence_length must be between 2 and {positions}")
        convolution = _positive_int(metadata, "conv_kernel_size", 65)
        if convolution % 2 == 0:
            raise ValueError("nystromformer conv_kernel_size must be odd")
        epsilon = metadata.get("layer_norm_eps", 1e-5)
        # TensorRT stores epsilon in FP32, where subnormal values can flush to zero.
        if type(epsilon) not in (int, float) or not (
            float.fromhex("0x1p-126") <= epsilon <= float.fromhex("0x1.fffffep127")
        ):
            raise ValueError("nystromformer layer_norm_eps must be a positive normal FP32 value")
        return cls(
            width,
            _positive_int(metadata, "vocab_size", 30000),
            heads,
            _positive_int(metadata, "num_hidden_layers", 12),
            _positive_int(metadata, "intermediate_size", 3072),
            positions + 2,
            max_length,
            convolution,
            epsilon,
        )
