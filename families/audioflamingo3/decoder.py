# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Audio Flamingo 3 language decoder (Qwen2) as one engine with a prefill-chunk and a one-row profile.

One call appends ``n`` rows at positions ``p .. p + n - 1``: each row is a token embedding, or a projected audio
row where ``use_audio`` is set (the reference's placeholder substitution). Every layer reads the active prefix of
its key/value cache, ``1 + p`` rows: row 0 is a permanently masked placeholder (so that the first call has a
non-empty cache input) and row ``1 + i`` holds position ``i``. It attends over the cached positions and the causal
rows of this call, and returns this call's key/value rows, which the runtime appends to the cache. The engine
returns the logits of the last row. The math follows Transformers' ``modeling_qwen2``: RMSNorm rounded before its weight, q/k/v biases,
rotate-half RoPE with float32 angles and cos/sin in the build precision, grouped-query attention, a SiLU MLP and an
untied LM head whose logits are rounded to the build precision as the reference's.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import BFLOAT16, Checkpoint, ModelConfig
from .graph import MASKED_SCORE, Graph, builder_config, new_network, serialize

PREFILL_CHUNK = 512
CACHE_ROWS_OPT = 2048  # cache rows the decode kernels are tuned for
_EW = trt.ElementWiseOperation
_MODEL = "language_model.model"


def rope_tables(positions: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """cos / sin [positions, head_dim] of ``cat(freqs, freqs)`` with float32 inverse frequencies and angles."""
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    inv_freq = (np.float32(1.0) / np.power(np.float32(theta), exponents)).astype(np.float32)
    angles = (np.arange(positions, dtype=np.float32)[:, None] * inv_freq[None, :]).astype(np.float32)
    angles = np.concatenate([angles, angles], axis=1).astype(np.float64)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _row_iota(g: Graph, rows: trt.ITensor) -> trt.ITensor:
    """0 .. n - 1 as int32 [n] for the int64 shape tensor ``rows`` = [n]."""
    fill = g.network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    fill.set_input(0, rows)
    fill.set_input(1, g.scalar0(0))
    fill.set_input(2, g.ints([1], (1,)))
    return fill.get_output(0)


def _work_table(g: Graph, values: np.ndarray) -> trt.ITensor:
    return g.array(values.astype(BFLOAT16) if g.work == trt.bfloat16 else values.astype(np.float32))


def _rope(g: Graph, x: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor, head_dim: int) -> trt.ITensor:
    """(x * cos) + (rotate_half(x) * sin) on [n, heads, head_dim], each product and the sum rounded to the build
    precision as the reference's elementwise operations are."""
    half = head_dim // 2
    order = g.ints(np.concatenate([np.arange(half, head_dim), np.arange(half)]), (head_dim,))
    swapped = g.network.add_gather(x, order, 2).get_output(0)  # [x2, x1]
    signs = _work_table(g, np.concatenate([-np.ones(half), np.ones(half)]).reshape(1, 1, head_dim))
    rotated = g.mul(swapped, signs)  # [-x2, x1], exact
    return g.add(g.mul(x, cos), g.mul(rotated, sin))


def _allowed(g: Graph, iota: trt.ITensor, cached: trt.ITensor) -> trt.ITensor:
    """[1, 1, n, 1 + p + n] mask: the cached positions (not the placeholder row 0) and the causal rows of this
    call. ``iota`` is 0 .. n - 1, ``cached`` is 0 .. p (the cache rows)."""
    row = g.reshape(iota, (-1, 1))
    column = g.reshape(iota, (1, -1))
    one = g.add(g.mul(row, g.ints([0], (1, 1))), g.ints([1], (1, 1)))  # [n, 1] of ones
    visible_cache = g.unary(g.binary(g.reshape(cached, (1, -1)), one, _EW.LESS), trt.UnaryOperation.NOT)
    visible_new = g.unary(g.binary(column, row, _EW.GREATER), trt.UnaryOperation.NOT)  # [n, n]
    allowed = g.concat([visible_cache, visible_new], axis=1)
    leading = g.ints([1, 1], (2,), np.int64)
    shape = g.concat([leading, g.network.add_shape(allowed).get_output(0)], axis=0)
    return g.reshape(allowed, shape)


def _attention(g: Graph, q, keys, values, allowed, config: ModelConfig):
    """Grouped-query attention with the query groups folded into the rows: q [n, heads, d], keys / values
    [m, kv_heads * d], ``allowed`` [1, 1, n, m]. Query head h reads key/value head h // (heads / kv_heads), as
    repeat_kv does. Scores, scale, mask and softmax are FP32; the probabilities are rounded to the build precision
    before the FP32 value product."""
    t = config.text
    heads, kv_heads, head_dim = t.num_heads, t.num_kv_heads, t.head_dim
    group = heads // kv_heads

    def kv_heads_first(rows):  # [m, kv] -> [kv_heads, m, d]
        return g.transpose(g.reshape(rows, (-1, kv_heads, head_dim)), (1, 0, 2))

    queries = g.reshape(g.transpose(q, (1, 0, 2)), (kv_heads, -1, head_dim))  # [kv_heads, group * n, d]
    scores = g.matmul(g.fp32(queries), g.fp32(kv_heads_first(keys)), transpose_b=True)  # [kv_heads, group*n, m]
    scores = g.mul(scores, g.scalar(head_dim ** -0.5, trt.float32, 3))
    flat_shape = g.network.add_shape(scores).get_output(0)
    mask_shape = g.slice(g.network.add_shape(allowed).get_output(0), (2,), (2,))  # [n, m]
    grouped = g.reshape(scores, g.concat([g.ints([kv_heads, group], (2,), np.int64), mask_shape], axis=0))
    grouped = g.select(allowed, grouped, g.scalar(MASKED_SCORE, trt.float32, 4))
    softmax = g.network.add_softmax(grouped)
    softmax.axes = 1 << 3
    probabilities = g.reshape(g.fp32(g.to_work(softmax.get_output(0))), flat_shape)
    context = g.matmul(probabilities, g.fp32(kv_heads_first(values)))  # [kv_heads, group * n, d]
    context = g.transpose(g.reshape(g.to_work(context), (heads, -1, head_dim)), (1, 0, 2))
    return g.reshape(context, (-1, heads * head_dim))


def _layer(g: Graph, x, cache_k, cache_v, cos, sin, allowed, prefix: str, config: ModelConfig):
    t = config.text
    hidden, kv, heads, kv_heads, head_dim = t.hidden_size, t.kv_dim, t.num_heads, t.num_kv_heads, t.head_dim
    normed = g.rms_norm(x, f"{prefix}.input_layernorm", hidden, t.rms_norm_eps)
    q = g.linear(normed, f"{prefix}.self_attn.q_proj", hidden, hidden, bias=True)
    k = g.linear(normed, f"{prefix}.self_attn.k_proj", kv, hidden, bias=True)
    v = g.linear(normed, f"{prefix}.self_attn.v_proj", kv, hidden, bias=True)
    q = _rope(g, g.reshape(q, (-1, heads, head_dim)), cos, sin, head_dim)
    k_rows = g.reshape(_rope(g, g.reshape(k, (-1, kv_heads, head_dim)), cos, sin, head_dim), (-1, kv))
    keys = g.concat([cache_k, k_rows], axis=0)
    values = g.concat([cache_v, v], axis=0)
    context = _attention(g, q, keys, values, allowed, config)
    x = g.add(x, g.linear(context, f"{prefix}.self_attn.o_proj", hidden, hidden, bias=False))
    normed = g.rms_norm(x, f"{prefix}.post_attention_layernorm", hidden, t.rms_norm_eps)
    gate = g.linear(normed, f"{prefix}.mlp.gate_proj", t.intermediate_size, hidden, bias=False)
    up = g.linear(normed, f"{prefix}.mlp.up_proj", t.intermediate_size, hidden, bias=False)
    x = g.add(x, g.linear(g.mul(g.silu(gate), up), f"{prefix}.mlp.down_proj", hidden, t.intermediate_size,
                          bias=False))
    return x, k_rows, v


def build_decoder_engine(checkpoint: Checkpoint, config: ModelConfig, precision: str, capacity: int,
                         verbose: bool, quant=None) -> bytes:
    """Profile 0 takes 1 .. PREFILL_CHUNK rows per call, profile 1 exactly one row; both share the weights and
    take 1 .. ``capacity`` cache rows (the placeholder plus up to ``capacity - 1`` cached positions). ``quant``
    (a quantization.QuantContext) builds the projections it covers as FP8 GEMMs."""
    t = config.text
    builder, network, _ = new_network(verbose)
    g = Graph(network, trt.bfloat16 if precision == "bf16" else trt.float32, checkpoint, quant)
    hidden, kv = t.hidden_size, t.kv_dim

    ids = network.add_input("input_ids", trt.int32, (-1,))
    use_audio = network.add_input("use_audio", trt.int32, (-1,))
    audio = network.add_input("audio_embeds", g.work, (-1, hidden))
    caches = [(network.add_input(f"cache_k_{i}", g.work, (-1, kv)),
               network.add_input(f"cache_v_{i}", g.work, (-1, kv))) for i in range(t.num_layers)]

    rows = g.slice(network.add_shape(ids).get_output(0), (0,), (1,))  # int64 [1] = n
    cache_rows = g.slice(network.add_shape(caches[0][0]).get_output(0), (0,), (1,))  # int64 [1] = 1 + p
    iota = _row_iota(g, rows)
    cached = _row_iota(g, cache_rows)
    positions = g.add(iota, g.sub(g.cast(cache_rows, trt.int32), g.ints([1], (1,))))

    table = g.weight(f"{_MODEL}.embed_tokens.weight", (t.vocab_size, hidden))
    x = network.add_gather(table, ids, 0).get_output(0)
    x = g.select(g.reshape(g.cast(use_audio, trt.bool), (-1, 1)), audio, x)

    cos, sin = rope_tables(capacity, t.head_dim, t.rope_theta)
    cos_rows = g.reshape(network.add_gather(_work_table(g, cos), positions, 0).get_output(0), (-1, 1, t.head_dim))
    sin_rows = g.reshape(network.add_gather(_work_table(g, sin), positions, 0).get_output(0), (-1, 1, t.head_dim))
    allowed = _allowed(g, iota, cached)

    presents = []
    for layer, (cache_k, cache_v) in enumerate(caches):
        x, k_rows, v_rows = _layer(g, x, cache_k, cache_v, cos_rows, sin_rows, allowed,
                                   f"{_MODEL}.layers.{layer}", config)
        presents += [(f"present_k_{layer}", k_rows), (f"present_v_{layer}", v_rows)]

    last_index = g.sub(g.cast(rows, trt.int32), g.ints([1], (1,)))
    last = network.add_gather(x, last_index, 0).get_output(0)  # [1, hidden]
    last = g.rms_norm(last, f"{_MODEL}.norm", hidden, t.rms_norm_eps)
    logits = g.fp32(g.linear(last, "language_model.lm_head", t.vocab_size, hidden, bias=False))
    logits.name = "logits"
    network.mark_output(logits)
    for name, tensor in presents:
        tensor.name = name
        network.mark_output(tensor)

    build_config = builder_config(builder, precision)
    if quant is not None:
        quant.configure(build_config)
    prefill = min(PREFILL_CHUNK, capacity)
    # The prefill tuning shape includes a full chunk and the largest cache
    # prefix it can legally append to, including the masked placeholder.
    for low, opt, high, cached in ((1, prefill, prefill, capacity - prefill + 1),
                                   (1, 1, 1, min(capacity, CACHE_ROWS_OPT))):
        profile = builder.create_optimization_profile()
        profile.set_shape("input_ids", (low,), (opt,), (high,))
        profile.set_shape("use_audio", (low,), (opt,), (high,))
        profile.set_shape("audio_embeds", (low, hidden), (opt, hidden), (high, hidden))
        for cache_k, cache_v in caches:
            for cache in (cache_k, cache_v):
                profile.set_shape(cache.name, (1, kv), (cached, kv), (capacity, kv))
        build_config.add_optimization_profile(profile)
    return serialize(builder, network, build_config, "decoder")
