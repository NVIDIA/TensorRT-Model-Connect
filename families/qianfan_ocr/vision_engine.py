# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-tile Qianfan-OCR vision transformer and multimodal projector.

The linear layers multiply in the network dtype: with FP32 operand copies the
vision GEMMs ran as FP32 GEMMs, about ten times slower per tile in BF16 builds.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import Checkpoint, QianfanOcrConfig
from .graph import DTYPES, Net, build_engine


def _layer(net: Net, ck: Checkpoint, config: QianfanOcrConfig,
           x: trt.ITensor, index: int) -> trt.ITensor:
    v = config.vision
    prefix = f"vision_model.encoder.layers.{index}"
    def weight(field: str) -> np.ndarray:
        return ck.get(f"{prefix}.{field}")

    heads = v.num_attention_heads
    head_dim = v.hidden_size // heads
    seq = x.shape[0]
    n = net.layer_norm(x, weight("norm1.weight"), weight("norm1.bias"), v.layer_norm_eps)
    qkv = net.linear(n, weight("attn.qkv.weight"), weight("attn.qkv.bias"), wide=False)
    # Checkpoint packs Q, K and V as three contiguous hidden-width matrices.
    qkv = net.reshape(qkv, (seq, 3, heads, head_dim), second_transpose=(1, 2, 0, 3))
    q, k, value = (net.gather(qkv, net.indices([part]), 0) for part in range(3))
    attended = net.attention(q, k, value, causal=False, scale=head_dim ** -0.5)
    attended = net.transpose_reshape(attended, (0, 2, 1, 3), (seq, v.hidden_size))
    projected = net.linear(attended, weight("attn.proj.weight"), weight("attn.proj.bias"), wide=False)
    x = net.add(x, net.mul(projected, net.constant(weight("ls1").reshape(1, v.hidden_size))))
    n = net.layer_norm(x, weight("norm2.weight"), weight("norm2.bias"), v.layer_norm_eps)
    mlp = net.gelu(net.linear(n, weight("mlp.fc1.weight"), weight("mlp.fc1.bias"), wide=False))
    mlp = net.linear(mlp, weight("mlp.fc2.weight"), weight("mlp.fc2.bias"), wide=False)
    return net.add(x, net.mul(mlp, net.constant(weight("ls2").reshape(1, v.hidden_size))))


def _populate(net: Net, ck: Checkpoint, config: QianfanOcrConfig) -> None:
    v = config.vision
    grid = v.image_size // v.patch_size
    patches = grid * grid
    patch_width = 3 * v.patch_size * v.patch_size
    pixels = net.network.add_input("pixel_patches", trt.float32, (patches, patch_width))
    prefix = "vision_model.embeddings"
    x = net.linear(net.cast(pixels, net.dtype),
                   ck.get(f"{prefix}.patch_embedding.weight").reshape(v.hidden_size, patch_width),
                   ck.get(f"{prefix}.patch_embedding.bias"), wide=False)
    cls = net.constant(ck.get(f"{prefix}.class_embedding").reshape(1, v.hidden_size))
    pos = ck.get(f"{prefix}.position_embedding").reshape(patches + 1, v.hidden_size)
    x = net.add(net.concat([cls, x], 0), net.constant(pos))

    for index in range(v.num_hidden_layers):
        x = _layer(net, ck, config, x, index)

    x = net.gather(x, net.indices(np.arange(1, patches + 1)), 0)
    half = grid // 2
    # Pixel shuffle v2 packs dy, dx, channels within each row-major 2x2 block.
    x = net.reshape(x, (half, 2, half, 2, v.hidden_size), second_transpose=(0, 2, 1, 3, 4))
    x = net.reshape(x, (v.image_tokens, 4 * v.hidden_size))
    # The projector is independently constructed with torch.nn.LayerNorm's epsilon.
    x = net.layer_norm(x, ck.get("mlp1.0.weight"), ck.get("mlp1.0.bias"), 1e-5)
    x = net.gelu(net.linear(x, ck.get("mlp1.1.weight"), ck.get("mlp1.1.bias"), wide=False))
    x = net.linear(x, ck.get("mlp1.3.weight"), ck.get("mlp1.3.bias"), wide=False)
    output = net.cast(x, trt.float32)
    output.name = "image_embeds"
    net.network.mark_output(output)


def build_vision_engine(ck: Checkpoint, config: QianfanOcrConfig, precision: str,
                        *, verbose: bool) -> bytes:
    return build_engine(lambda net: _populate(net, ck, config), DTYPES[precision], [], verbose=verbose)
