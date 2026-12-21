# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint inputs before starting either TensorRT build."""

import json
import math

from safetensors import safe_open


def tensor_schema():
    """Tensor names and shapes for the one supported UDOP topology."""
    width, heads, layers = 1024, 16, 24
    shapes = {
        "shared.weight": (33201, width),
        "patch_embed.proj.weight": (width, 3, 16, 16),
        "patch_embed.proj.bias": (width,),
        **{
            f"encoder.cell_2d_embedding.{axis}_position_embeddings.weight": (1024, width)
            for axis in "xy"
        },
    }
    for stack in ("encoder", "decoder"):
        shapes[f"{stack}.final_layer_norm.weight"] = (width,)
        shapes[f"{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = (
            32,
            heads,
        )
        for index in (1, 2):
            shapes[f"{stack}.relative_bias.biases.{index}.relative_attention_bias.weight"] = (
                32,
                heads,
            )
        for layer in range(layers):
            block = f"{stack}.block.{layer}.layer."
            attention = (
                ["SelfAttention", "EncDecAttention"] if stack == "decoder" else ["SelfAttention"]
            )
            for index, kind in enumerate(attention):
                prefix = f"{block}{index}."
                shapes[prefix + "layer_norm.weight"] = (width,)
                for projection in "qkvo":
                    shapes[f"{prefix}{kind}.{projection}.weight"] = (width, width)
            ff = f"{block}{len(attention)}."
            shapes[ff + "layer_norm.weight"] = (width,)
            shapes[ff + "DenseReluDense.wi.weight"] = (4096, width)
            shapes[ff + "DenseReluDense.wo.weight"] = (width, 4096)
    return shapes


def check_weight_header(path, expected=None):
    expected = tensor_schema() if expected is None else expected
    with safe_open(path, framework="np") as weights:
        actual = set(weights.keys())
        if actual != expected.keys():
            raise ValueError(
                f"UDOP weight names differ: missing={sorted(expected.keys() - actual)}, "
                f"unexpected={sorted(actual - expected.keys())}"
            )
        for name, shape in expected.items():
            tensor = weights.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"UDOP weight {name} must be F32 with shape {shape}")


def _token_ids(data):
    model = data["model"]
    vocab = model["vocab"]
    if (
        model["type"] != "Unigram"
        or model["byte_fallback"] is not False
        or not 1 <= len(vocab) <= 33201
        or type(model["unk_id"]) is not int
        or not 0 <= model["unk_id"] < len(vocab)
    ):
        raise ValueError("invalid UDOP tokenizer model")

    contents = {}
    for index, (piece, score) in enumerate(vocab):
        if (
            not isinstance(piece, str)
            or not piece
            or piece in contents
            or type(score) not in (int, float)
            or not math.isfinite(score)
        ):
            raise ValueError("invalid or duplicate UDOP vocabulary token")
        contents[piece] = index
    by_id = {index: piece for piece, index in contents.items()}
    added_ids = set()
    for entry in data["added_tokens"]:
        index, piece = entry["id"], entry["content"]
        if (
            type(index) is not int
            or not 0 <= index < 33201
            or index in added_ids
            or not isinstance(piece, str)
            or not piece
            or entry["special"] is not True
            or contents.get(piece, index) != index
            or by_id.get(index, piece) != piece
        ):
            raise ValueError("invalid UDOP added token")
        added_ids.add(index)
        contents[piece] = index
        by_id[index] = piece
    if (
        len(by_id) != 33201
        or by_id.get(0) != "<pad>"
        or by_id.get(1) != "</s>"
        or by_id[model["unk_id"]] != "<unk>"
        or not {0, 1}.issubset(added_ids)
    ):
        raise ValueError("UDOP tokenizer does not cover the decoder vocabulary")


def check_tokenizer(serialized):
    data = json.loads(serialized)
    metaspace = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}
    eos = {"SpecialToken": {"id": "</s>", "type_id": 0}}
    first = {"Sequence": {"id": "A", "type_id": 0}}
    second = {"Sequence": {"id": "B", "type_id": 0}}
    expected_post = {
        "type": "TemplateProcessing",
        "single": [first, eos],
        "pair": [first, eos, second, eos],
        "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
    }
    if (
        len(serialized) > 8 << 20
        or data["version"] != "1.0"
        or any(data[key] is not None for key in ("normalizer", "truncation", "padding"))
        or data["decoder"] != metaspace
        or data["post_processor"] != expected_post
        or data["pre_tokenizer"]
        != {"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, metaspace]}
    ):
        raise ValueError("unsupported UDOP tokenizer pipeline")
    _token_ids(data)
