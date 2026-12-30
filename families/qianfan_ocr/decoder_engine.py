# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qianfan-OCR text decoder as a prefill engine and a one-token decode engine.

Both engines take ``inputs_embeds [S, hidden]`` (float32; the runtime gathers
token rows and places image features) and the Qwen3 rotary table
``rotary_cos`` / ``rotary_sin [S, head_dim / 2]`` (one angle per rotary pair). Each layer
returns this call's key and value rows ``present_key_<i>`` /
``present_value_<i> [S, kv_heads, head_dim]``, which the runtime binds directly
into its sequence-major cache. The prefill engine attends causally within the
prompt; the decode engine reads the cached rows ``past_key_<i>`` /
``past_value_<i> [P, kv_heads, head_dim]`` and attends one query to all of them
plus its own row. ``logits [1, vocab]`` are the float32 scores of the last row.
"""

from __future__ import annotations

import tensorrt as trt

from .checkpoint import Checkpoint, QianfanOcrConfig
from .graph import DTYPES, Net, build_engine
from .quantization import STEMS, QuantContext

_PREFIX = "language_model.model"
# Tactic selection point for prompt rows and cached rows.
_OPT_ROWS = 1024


def _rotate(net: Net, tensor: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor) -> trt.ITensor:
    """Rotate the first and second halves of each Qwen3 head as pairs."""
    half = tensor.shape[-1] // 2
    wide = net.cast(tensor, trt.float32)
    first = net.gather(wide, net.indices(range(half)), 2)
    second = net.gather(wide, net.indices(range(half, 2 * half)), 2)
    out_first = net.sub(net.mul(first, cos), net.mul(second, sin))
    out_second = net.add(net.mul(second, cos), net.mul(first, sin))
    return net.cast(net.concat([out_first, out_second], 2), tensor.dtype)


def _layer(net: Net, x: trt.ITensor, index: int, ck: Checkpoint, config: QianfanOcrConfig,
           cos: trt.ITensor, sin: trt.ITensor, decode: bool,
           quant: QuantContext | None) -> trt.ITensor:
    t = config.text
    network = net.network
    p = f"{_PREFIX}.layers.{index}"
    heads, kv_heads, head_dim = t.num_attention_heads, t.num_key_value_heads, t.head_dim
    eps = t.rms_norm_eps

    def project(rows: trt.ITensor, module: str) -> trt.ITensor:
        weight = ck.get(f"{p}.{module}.weight")
        name = f"layer.{index}.{STEMS[module]}"
        if quant is not None and quant.quantized(name):
            return quant.project(network, rows, weight, name)
        return net.linear(rows, weight)

    h = net.rms_norm(x, ck.get(f"{p}.input_layernorm.weight"), eps)
    query = net.reshape(project(h, "self_attn.q_proj"), (0, heads, head_dim))
    key = net.reshape(project(h, "self_attn.k_proj"), (0, kv_heads, head_dim))
    value = net.reshape(project(h, "self_attn.v_proj"), (0, kv_heads, head_dim))
    query = net.rms_norm(query, ck.get(f"{p}.self_attn.q_norm.weight"), eps)
    key = net.rms_norm(key, ck.get(f"{p}.self_attn.k_norm.weight"), eps)
    query = _rotate(net, query, cos, sin)
    key = _rotate(net, key, cos, sin)

    for name, tensor in ((f"present_key_{index}", key), (f"present_value_{index}", value)):
        tensor.name = name
        network.mark_output(tensor)
    if decode:
        past_key = network.add_input(f"past_key_{index}", net.dtype, (-1, kv_heads, head_dim))
        past_value = network.add_input(f"past_value_{index}", net.dtype, (-1, kv_heads, head_dim))
        key = net.concat([past_key, key], 0)
        value = net.concat([past_value, value], 0)

    def heads_first(tensor: trt.ITensor, count: int) -> trt.ITensor:
        return net.reshape(tensor, (1, -1, count, head_dim), second_transpose=(0, 2, 1, 3))

    context = net.attention(
        heads_first(query, heads),
        heads_first(key, kv_heads),
        heads_first(value, kv_heads),
        causal=not decode,
        scale=head_dim ** -0.5,
    )
    context = net.transpose_reshape(context, (0, 2, 1, 3), (-1, heads * head_dim))
    attended = project(context, "self_attn.o_proj")
    x = net.add(x, attended)

    h = net.rms_norm(x, ck.get(f"{p}.post_attention_layernorm.weight"), eps)
    gate = project(h, "mlp.gate_proj")
    up = project(h, "mlp.up_proj")
    mlp = project(net.silu_product(gate, up), "mlp.down_proj")
    return net.add(x, mlp)


def _populate(net: Net, ck: Checkpoint, config: QianfanOcrConfig, decode: bool,
              quant: QuantContext | None) -> None:
    t = config.text
    network = net.network
    half = t.head_dim // 2
    rows = 1 if decode else -1
    embeds = network.add_input("inputs_embeds", trt.float32, (rows, t.hidden_size))
    cos = network.add_input("rotary_cos", trt.float32, (rows, half))
    sin = network.add_input("rotary_sin", trt.float32, (rows, half))
    cos3 = net.reshape(cos, (0, 1, half))
    sin3 = net.reshape(sin, (0, 1, half))

    x = net.cast(embeds, net.dtype)
    for index in range(t.num_hidden_layers):
        x = _layer(net, x, index, ck, config, cos3, sin3, decode, quant)
    last = x if decode else net.last_row(x)
    last = net.rms_norm(last, ck.get(f"{_PREFIX}.norm.weight"), t.rms_norm_eps)
    logits = net.linear(last, ck.get("language_model.lm_head.weight"), output_dtype=trt.float32)
    logits.name = "logits"
    network.mark_output(logits)


def build_decoder_engines(ck: Checkpoint, config: QianfanOcrConfig, precision: str,
                          max_rows: int, *, verbose: bool,
                          quant: QuantContext | None = None) -> tuple[bytes, bytes]:
    """The prefill and decode plans for a cache of ``max_rows`` rows.

    With ``quant`` the decoder projections it lists run as FP8 GEMMs.
    """
    t = config.text
    half = t.head_dim // 2
    dtype = DTYPES[precision]
    opt = min(_OPT_ROWS, max_rows - 1)
    prefill_profile = {
        "inputs_embeds": ((1, t.hidden_size), (opt, t.hidden_size), (max_rows, t.hidden_size)),
        "rotary_cos": ((1, half), (opt, half), (max_rows, half)),
        "rotary_sin": ((1, half), (opt, half), (max_rows, half)),
    }
    cached = (t.num_key_value_heads, t.head_dim)
    decode_profile = {}
    for index in range(t.num_hidden_layers):
        for kind in ("key", "value"):
            decode_profile[f"past_{kind}_{index}"] = (
                (1, *cached), (opt, *cached), (max_rows - 1, *cached))
    configure = None if quant is None else quant.configure
    prefill = build_engine(lambda net: _populate(net, ck, config, False, quant), dtype,
                           [prefill_profile], verbose=verbose, configure=configure)
    decode = build_engine(lambda net: _populate(net, ck, config, True, quant), dtype,
                          [decode_profile], verbose=verbose, configure=configure)
    return prefill, decode
