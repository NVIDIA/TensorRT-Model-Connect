# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected safetensors tensors for the text encoder and denoiser."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

from .checkpoint import BLOCKS, FFN_DIM, FREQ_DIM, HIDDEN, TEXT_DIM, read_json


def dit_shapes():
    shapes = {
        "patch_embedding.weight": (HIDDEN, 16, 1, 2, 2),
        "patch_embedding.bias": (HIDDEN,),
        "scale_shift_table": (1, 2, HIDDEN),
    }

    def linear(prefix, inputs, outputs):
        shapes[f"{prefix}.weight"] = (outputs, inputs)
        shapes[f"{prefix}.bias"] = (outputs,)

    linear("condition_embedder.time_embedder.linear_1", FREQ_DIM, HIDDEN)
    linear("condition_embedder.time_embedder.linear_2", HIDDEN, HIDDEN)
    linear("condition_embedder.time_proj", HIDDEN, 6 * HIDDEN)
    linear("condition_embedder.text_embedder.linear_1", TEXT_DIM, HIDDEN)
    linear("condition_embedder.text_embedder.linear_2", HIDDEN, HIDDEN)
    linear("proj_out", HIDDEN, 64)
    for index in range(BLOCKS):
        block = f"blocks.{index}"
        shapes[f"{block}.scale_shift_table"] = (1, 6, HIDDEN)
        shapes[f"{block}.norm2.weight"] = (HIDDEN,)
        shapes[f"{block}.norm2.bias"] = (HIDDEN,)
        for attention in ("attn1", "attn2"):
            prefix = f"{block}.{attention}"
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                linear(f"{prefix}.{projection}", HIDDEN, HIDDEN)
            for side in ("q", "k"):
                shapes[f"{prefix}.norm_{side}.weight"] = (HIDDEN,)
        linear(f"{block}.ffn.net.0.proj", HIDDEN, FFN_DIM)
        linear(f"{block}.ffn.net.2", FFN_DIM, HIDDEN)
    return shapes


def text_shapes():
    shapes = {"shared.weight": (256384, TEXT_DIM), "encoder.final_layer_norm.weight": (TEXT_DIM,)}
    for index in range(24):
        block = f"encoder.block.{index}.layer"
        attn = f"{block}.0.SelfAttention"
        for projection in ("q", "k", "v", "o"):
            shapes[f"{attn}.{projection}.weight"] = (TEXT_DIM, TEXT_DIM)
        shapes[f"{attn}.relative_attention_bias.weight"] = (32, 64)
        shapes[f"{block}.0.layer_norm.weight"] = (TEXT_DIM,)
        shapes[f"{block}.1.layer_norm.weight"] = (TEXT_DIM,)
        ffn = f"{block}.1.DenseReluDense"
        shapes[f"{ffn}.wi_0.weight"] = (10240, TEXT_DIM)
        shapes[f"{ffn}.wi_1.weight"] = (10240, TEXT_DIM)
        shapes[f"{ffn}.wo.weight"] = (TEXT_DIM, 10240)
    return shapes


@contextmanager
def open_shards(directory: Path, index_name: str, shapes: dict):
    """Validate the full shard index and headers before materializing tensors."""
    from safetensors import safe_open

    index = read_json(directory / index_name).get("weight_map")
    if not isinstance(index, dict) or index.keys() != shapes.keys():
        raise ValueError(f"{directory}: unexpected checkpoint tensor keys")
    with ExitStack() as stack:
        readers = {}
        for name in index.values():
            if (
                not isinstance(name, str)
                or name != Path(name).name
                or not name.endswith(".safetensors")
            ):
                raise ValueError(f"{directory}: invalid checkpoint shard filename {name!r}")
            if name not in readers:
                readers[name] = stack.enter_context(safe_open(directory / name, framework="np"))
        for name, shape in shapes.items():
            tensor = readers[index[name]].get_slice(name)
            if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"{directory}: {name} must be F32 with shape {shape}")
        yield {name: readers[index[name]] for name in shapes}
