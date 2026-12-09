# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-Layer Embedding (PLE) lexical injection graph and BF16 n-gram table writer."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .trt_ops import TrtGraph


def write_ngram_table(
    checkpoint: SafetensorsCheckpoint, config: Qwen4MoeTextConfig, writer
) -> dict:
    """Stream the original n-gram rows and preserve their checkpoint encoding."""
    if not config.ple_layer_ids:
        return {}
    layer_idx = config.ple_layer_ids[0] - 1
    prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
    shard_re = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight")

    shards = sorted(
        (int(m.group(1)), key)
        for key in checkpoint.keys_to_files
        if (m := shard_re.fullmatch(key)) is not None
    )
    unsharded_key = prefix + "ngram_embedding.weight"
    if shards:
        if [idx for idx, _ in shards] != list(range(len(shards))):
            raise ValueError("qwen4_moe PLE shards must be contiguous starting from shard_0")
        keys = [key for _, key in shards]
    elif checkpoint.has_key(unsharded_key):
        keys = [unsharded_key]
    else:
        raise ValueError(f"Missing PLE n-gram embedding table under {prefix}")

    ngram_heads = config.ngram_heads
    head_dim = config.ple_head_dim
    multipliers = checkpoint.tensor(prefix + "layer_multipliers", np.int64, (config.ngram_size,))
    vocab_sizes = checkpoint.tensor(prefix + "ngram_heads_vocab_sizes", np.int64, (ngram_heads,))
    offsets = checkpoint.tensor(prefix + "ngram_heads_offsets", np.int64, (ngram_heads,))

    scale_key = prefix + "ngram_embedding.weight_scale"
    scaled = checkpoint.has_key(scale_key)
    if scaled:
        if checkpoint.weight_dtype != np.float16:
            raise ValueError("Qwen4-MoE E4M3 lexical lookup requires FP16 compute")
        # The published gather casts the checkpoint scale to the hidden dtype before multiply.
        scale = np.float16(checkpoint.tensor(scale_key, np.float32, (1,))[0])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid Qwen4-MoE FP8 lexical table scale")
        dtype = np.dtype(ml_dtypes.float8_e4m3fn)
    else:
        dtype = np.dtype(ml_dtypes.bfloat16)
    blocks: list[tuple[np.ndarray, int]] = []
    total_rows = 0
    for key in keys:
        tensor = checkpoint.array(key)
        if (
            tensor.dtype != dtype.newbyteorder("<")
            or tensor.ndim != 2
            or tensor.shape[1] != head_dim
            or tensor.shape[0] < 1
        ):
            raise ValueError(
                f"Invalid PLE {dtype} shard {key}: expected {dtype} [>=1, {head_dim}], "
                f"got {tensor.dtype} {tensor.shape}"
            )
        blocks.append((tensor, int(tensor.shape[0])))
        total_rows += int(tensor.shape[0])

    prev_end = 0
    for offset, size in zip(offsets.tolist(), vocab_sizes.tolist(), strict=True):
        if size <= 0 or offset < prev_end or offset + size > total_rows:
            raise ValueError(
                f"Invalid PLE head range offset={offset}, size={size}, total_rows={total_rows}"
            )
        prev_end = offset + size

    # Stream in bounded ~8 MiB chunks without copying the entire table into RAM.
    rows_per_chunk = max(1, (8 * 1024 * 1024) // (head_dim * dtype.itemsize))
    with writer.open_section("ngram_e4m3.bin" if scaled else "ngram_bf16.bin") as output:
        for tensor, rows in blocks:
            for start in range(0, rows, rows_per_chunk):
                part = np.ascontiguousarray(tensor[start : start + rows_per_chunk]).view(np.uint8)
                output.write(memoryview(part).cast("B"))

    metadata = {
        "layer_index": layer_idx,
        "ngram_size": config.ngram_size,
        "heads_per_ngram": config.heads_per_ngram,
        "head_dim": head_dim,
        "table_rows": total_rows,
        "layer_multipliers": multipliers.tolist(),
        "ngram_heads_vocab_sizes": vocab_sizes.tolist(),
        "ngram_heads_offsets": offsets.tolist(),
    }
    if scaled:
        # Precompute the 256 possible scaled FP16 values, keeping the large table packed.
        codes = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn)
        lut = (codes.astype(np.float16) * scale).astype("<f2")
        with writer.open_section("ngram_fp16_lut.bin") as output:
            output.write(lut.tobytes())
        metadata["fp16_scale"] = float(scale)
    writer.add_json("ngram_layout.json", metadata)
    return metadata


def combine_ple_residual(
    g: TrtGraph,
    hyper_states: trt.ITensor,
    shared: trt.ITensor,
    conv_silu: trt.ITensor,
) -> trt.ITensor:
    """Add hyper + shared + conv_silu in FP32 and cast to BF16 once, matching the reference."""
    import tensorrt as trt

    return g.cast(
        g.add(
            g.add(g.cast(hyper_states, trt.float32), g.cast(shared, trt.float32)),
            g.cast(conv_silu, trt.float32),
        ),
        g.dtype,
    )


def lexical_injection(
    g: TrtGraph,
    embeddings: trt.ITensor,
    hyper_states: trt.ITensor,
    history: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Compute PLE gated lexical injection and updated dilated-conv history.

    ``embeddings`` is BF16 ``[T, ple_embed_dim]``, ``hyper_states`` is BF16
    ``[T, hc_count * hidden_size]``, and ``history`` is BF16
    ``[(ple_conv_kernel_size - 1) * ngram_size, hc_count * hidden_size]``.
    """
    import tensorrt as trt
    streams = config.hc_count
    hidden = config.hidden_size
    channels = config.hc_hidden_size
    ple_dim = config.ple_embed_dim
    kernel_size = config.ple_conv_kernel_size
    dilation = config.ngram_size
    hist_len = config.ple_conv_state_len
    prefix = f"model.language_model.layers.{layer_idx}.ple."

    if (
        embeddings.dtype != g.dtype
        or tuple(embeddings.shape)[1:] != (ple_dim,)
        or hyper_states.dtype != g.dtype
        or tuple(hyper_states.shape)[1:] != (channels,)
        or history.dtype != g.dtype
        or tuple(history.shape) != (hist_len, channels)
    ):
        raise ValueError("Invalid Qwen4-MoE PLE input tensor shapes or dtypes")

    key_w = checkpoint.bf16(prefix + "key_proj.weight", (channels, ple_dim))
    val_w = checkpoint.bf16(prefix + "value_proj.weight", (hidden, ple_dim))
    norm_k_w = checkpoint.bf16(prefix + "norm_key.weight", (channels,), fp32=True).reshape(
        1, streams, hidden
    )
    norm_q_w = checkpoint.bf16(prefix + "norm_query.weight", (channels,), fp32=True).reshape(
        1, streams, hidden
    )
    norm_c_w = checkpoint.bf16(prefix + "norm_conv.weight", (channels,), fp32=True).reshape(
        1, streams, hidden
    )
    conv_w = checkpoint.bf16(prefix + "conv1d.weight", (channels, 1, kernel_size), fp32=True)

    key_proj = g.linear(embeddings, key_w, out_dtype=g.dtype, fp32_accum=True)
    key = g.rms_norm_zero_centered(
        g.reshape(key_proj, (0, streams, hidden)),
        norm_k_w,
        config.rms_norm_eps,
        axis=2,
        out_dtype=g.dtype,
    )
    query = g.rms_norm_zero_centered(
        g.reshape(hyper_states, (0, streams, hidden)),
        norm_q_w,
        config.rms_norm_eps,
        axis=2,
        out_dtype=g.dtype,
    )
    value = g.reshape(
        g.linear(embeddings, val_w, out_dtype=g.dtype, fp32_accum=True), (0, 1, hidden)
    )

    # Gate computed in FP32 to avoid BF16 rounding/underflow on dot product and sqrt.
    dot = g.n.add_reduce(
        g.mul(g.cast(key, trt.float32), g.cast(query, trt.float32)),
        trt.ReduceOperation.SUM,
        1 << 2,
        keep_dims=True,
    ).get_output(0)
    gate = g.div(dot, g.scalar(math.sqrt(hidden), 3, np.float32))
    bounded = g.elt(
        g.unary(gate, trt.UnaryOperation.ABS),
        g.scalar(1e-6, 3, np.float32),
        trt.ElementWiseOperation.MAX,
    )
    signed_sqrt = g.mul(
        g.unary(bounded, trt.UnaryOperation.SQRT),
        g.unary(gate, trt.UnaryOperation.SIGN),
    )
    gate_act = g.sigmoid(signed_sqrt)
    shared_fp32 = g.mul(g.cast(value, trt.float32), gate_act)
    shared = g.reshape(g.cast(shared_fp32, g.dtype), (0, channels))

    current = g.reshape(
        g.rms_norm_zero_centered(
            g.reshape(shared, (0, streams, hidden)),
            norm_c_w,
            config.rms_norm_eps,
            axis=2,
            out_dtype=g.dtype,
        ),
        (0, channels),
    )

    timeline = g.concat([history, current], axis=0)
    size = g.n.add_shape(current).get_output(0)
    acc = None
    for tap in range(kernel_size):
        part = g.n.add_slice(timeline, (dilation * tap, 0), (1, channels), (1, 1))
        part.set_input(2, size)
        term = g.mul(
            g.cast(part.get_output(0), trt.float32),
            g.const(conv_w[:, 0, tap].reshape(1, channels)),
        )
        acc = term if acc is None else g.add(acc, term)
    assert acc is not None
    conv_silu = g.silu(acc, out_dtype=g.dtype)

    tokens = g.n.add_slice(size, (0,), (1,), (1,)).get_output(0)
    coord_dtype = np.int64 if size.dtype == trt.int64 else np.int32
    start = g.concat([tokens, g.const(np.array([0], dtype=coord_dtype))], axis=0)
    tail = g.n.add_slice(timeline, (0, 0), (hist_len, channels), (1, 1))
    tail.set_input(1, start)
    # Match reference order: (hyper.float() + shared.float() + conv.float()).to(bf16) with one cast.
    updated_hyper = combine_ple_residual(g, hyper_states, shared, conv_silu)
    return updated_hyper, tail.get_output(0)
