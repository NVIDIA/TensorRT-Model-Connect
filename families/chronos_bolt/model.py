# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete Chronos-Bolt checkpoint-to-bundle build path."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import tensorrt as trt

from . import graph_ops
from .checkpoint_mapper import (
    WeightDict,
    _load_tensor,
    _open_safetensors,
    _target_np_dtype,
    _transpose_2d,
)
from .config import ModelConfig
from .quantization import calibrate_chronos_bolt
from .time_series_trt import (
    add_gelu,
    add_linear,
    add_named_output,
    add_patchify,
    add_scalar,
    build_serialized_network,
    create_network,
)

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _chronos_raw_config(config: Any) -> dict[str, Any]:
    raw = getattr(config, "raw", {}) or {}
    chronos_cfg = raw.get("chronos_config")
    if isinstance(chronos_cfg, dict):
        return chronos_cfg
    return raw


def _first_positive_int(raw: dict[str, Any], keys: tuple[str, ...], fallback: int) -> int:
    for key in keys:
        value = raw.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return fallback


def _load_all_tensors(
    model_dir: str | Path,
    *,
    precision: str,
    fp32_layers: tuple[int, ...],
    num_encoder_layers: int,
    num_decoder_layers: int,
) -> WeightDict:
    readers = _open_safetensors(Path(model_dir))
    target_dtype = _target_np_dtype(precision)
    weights = WeightDict()
    fp32_layers_set = frozenset(fp32_layers)
    # Encoder/decoder blocks are followed by input, output, shared, bias, Q/K selectors.
    input_selector = num_encoder_layers + num_decoder_layers
    output_selector = input_selector + 1
    shared_selector = input_selector + 2
    bias_selector = input_selector + 3
    decoder_self_qk_selector = input_selector + 4
    tensor_map = getattr(readers, "tensor_map", {})
    for name in sorted(tensor_map):
        arr = _load_tensor(readers, name)
        selected_fp32 = (
            any(
                layer in fp32_layers_set and name.startswith(f"encoder.block.{layer}.")
                for layer in range(num_encoder_layers)
            )
            or any(
                num_encoder_layers + layer in fp32_layers_set
                and name.startswith(f"decoder.block.{layer}.")
                for layer in range(num_decoder_layers)
            )
            or (input_selector in fp32_layers_set and name.startswith("input_patch_embedding."))
            or (output_selector in fp32_layers_set and name.startswith("output_patch_embedding."))
            or (shared_selector in fp32_layers_set and name == "shared.weight")
        )
        decoder_self_qk = (
            ".layer.0.SelfAttention.q.weight" in name or ".layer.0.SelfAttention.k.weight" in name
        ) and name.startswith("decoder.block.")
        if decoder_self_qk and decoder_self_qk_selector not in fp32_layers_set:
            selected_fp32 = False
        tensor_precision = (
            "fp32"
            if selected_fp32 and (bias_selector in fp32_layers_set or not name.endswith(".bias"))
            else precision
        )
        if (
            arr.ndim == 2
            and "relative_attention_bias" not in name
            and (
                ".SelfAttention." in name
                or ".EncDecAttention." in name
                or ".DenseReluDense." in name
            )
        ):
            weights[name] = _transpose_2d(arr, name, precision=tensor_precision)
        else:
            dtype = (
                np.float32
                if (
                    (
                        selected_fp32
                        and (bias_selector in fp32_layers_set or not name.endswith(".bias"))
                    )
                    or name.endswith("layer_norm.weight")
                    or name.endswith("final_layer_norm.weight")
                    or "relative_attention_bias" in name
                )
                else target_dtype
            )
            weights[name] = np.ascontiguousarray(arr, dtype=dtype)
    return weights


def _is_finite(network: trt.INetworkDefinition, x: trt.ITensor) -> trt.ITensor:
    eq = network.add_elementwise(x, x, trt.ElementWiseOperation.EQUAL).get_output(0)
    return eq


def _add_residual_block(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    precision: str,
    activation: str = "relu",
) -> trt.ITensor:
    hidden = add_linear(
        network,
        inp,
        weights[f"{prefix}.hidden_layer.weight"],
        weights.get(f"{prefix}.hidden_layer.bias"),
        precision=precision,
        fp32_accumulation=(precision == "fp16"),
    )
    if activation == "gelu":
        hidden = add_gelu(network, hidden)
    else:
        hidden = network.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
    out = add_linear(
        network,
        hidden,
        weights[f"{prefix}.output_layer.weight"],
        weights.get(f"{prefix}.output_layer.bias"),
        precision=precision,
        fp32_accumulation=(precision == "fp16"),
    )
    residual = add_linear(
        network,
        inp,
        weights[f"{prefix}.residual_layer.weight"],
        weights.get(f"{prefix}.residual_layer.bias"),
        precision=precision,
        fp32_accumulation=(precision == "fp16"),
    )
    return network.add_elementwise(out, residual, trt.ElementWiseOperation.SUM).get_output(0)


def _make_encoder_mask(
    network: trt.INetworkDefinition,
    attention_mask: trt.ITensor,
    *,
    seq_len: int,
    num_heads: int,
    rel_bias: np.ndarray | None,
    num_buckets: int,
    max_distance: int,
) -> trt.ITensor:
    one = add_scalar(network, (1, seq_len), 1.0)
    invalid = network.add_elementwise(one, attention_mask, trt.ElementWiseOperation.SUB).get_output(
        0
    )
    invalid = network.add_elementwise(
        invalid,
        add_scalar(network, (1, seq_len), -1.0e9),
        trt.ElementWiseOperation.PROD,
    ).get_output(0)
    mask = network.add_shuffle(invalid)
    mask.reshape_dims = (1, 1, 1, seq_len)
    mask_t = mask.get_output(0)
    if rel_bias is not None:
        buckets = graph_ops.make_t5_relative_position_bias(
            num_heads=num_heads,
            max_seq_len=seq_len,
            num_buckets=num_buckets,
            max_distance=max_distance,
        )
        bias = rel_bias[buckets.flatten()].reshape(seq_len, seq_len, num_heads).transpose(2, 0, 1)
        bias_t = graph_ops.add_constant(
            network,
            (1, num_heads, seq_len, seq_len),
            bias.reshape(1, num_heads, seq_len, seq_len).astype(np.float32),
            dtype=np.float32,
        )
        mask_t = network.add_elementwise(mask_t, bias_t, trt.ElementWiseOperation.SUM).get_output(0)
        return mask_t
    mask_heads = network.add_concatenation([mask_t] * num_heads)
    mask_heads.axis = 1
    return mask_heads.get_output(0)


def _add_projections(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    parts: tuple[str, ...],
    module: str,
    in_width: int,
    out_width: int,
    quant_ctx=None,
) -> list[trt.ITensor]:
    """Projections ``parts`` of ``prefix`` that read ``inp``; FP8 when ``module`` is quantized.

    Projections that read the same input share one Quantize/Dequantize pair.
    """
    if quant_ctx is not None and quant_ctx.should_quantize(module):
        quantized = quant_ctx.quantize_input(network, inp, module)
        return [quant_ctx.matmul(network, quantized, module, index) for index in range(len(parts))]
    return [
        graph_ops.add_matmul_rhs_constant(
            network,
            inp,
            in_width,
            out_width,
            weights[f"{prefix}.{part}.weight"],
            fp32_accumulation=(inp.dtype == trt.float16),
        )
        for part in parts
    ]


def _add_t5_attention_rows(
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    q_seq: int,
    kv: trt.ITensor | None = None,
    kv_seq: int | None = None,
    mask: trt.ITensor | None = None,
    quant_ctx=None,
) -> trt.ITensor:
    kv_seq = q_seq if kv_seq is None else kv_seq
    width = num_heads * head_dim
    if kv is None:
        q, k, v = _add_projections(
            network,
            hidden,
            weights,
            prefix=prefix,
            parts=("q", "k", "v"),
            module=f"{prefix}.qkv",
            in_width=hidden_size,
            out_width=width,
            quant_ctx=quant_ctx,
        )
    else:
        (q,) = _add_projections(
            network,
            hidden,
            weights,
            prefix=prefix,
            parts=("q",),
            module=f"{prefix}.q",
            in_width=hidden_size,
            out_width=width,
            quant_ctx=quant_ctx,
        )
        k, v = _add_projections(
            network,
            kv,
            weights,
            prefix=prefix,
            parts=("k", "v"),
            module=f"{prefix}.kv",
            in_width=hidden_size,
            out_width=width,
            quant_ctx=quant_ctx,
        )
    if mask is not None and mask.dtype != q.dtype:
        mask = network.add_cast(mask, q.dtype).get_output(0)
    ctx = graph_ops.add_attention_from_rows(
        network,
        q,
        k,
        v,
        num_heads=num_heads,
        head_dim=head_dim,
        q_seq=q_seq,
        kv_seq=kv_seq,
        mask=mask,
        scale=1.0,
    )
    (out,) = _add_projections(
        network,
        ctx,
        weights,
        prefix=prefix,
        parts=("o",),
        module=f"{prefix}.o",
        in_width=width,
        out_width=hidden_size,
        quant_ctx=quant_ctx,
    )
    return out


def _add_t5_ffn(
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    hidden_size: int,
    d_ff: int,
    eps_t: trt.ITensor,
    quant_ctx=None,
) -> trt.ITensor:
    norm = graph_ops.add_rms_norm(
        network,
        hidden,
        hidden_size,
        weights[f"{prefix}.layer_norm.weight"],
        eps_t,
        dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
    )
    (ff,) = _add_projections(
        network,
        norm,
        weights,
        prefix=f"{prefix}.DenseReluDense",
        parts=("wi",),
        module=f"{prefix}.DenseReluDense.wi",
        in_width=hidden_size,
        out_width=d_ff,
        quant_ctx=quant_ctx,
    )
    ff = network.add_activation(ff, trt.ActivationType.RELU).get_output(0)
    (ff,) = _add_projections(
        network,
        ff,
        weights,
        prefix=f"{prefix}.DenseReluDense",
        parts=("wo",),
        module=f"{prefix}.DenseReluDense.wo",
        in_width=d_ff,
        out_width=hidden_size,
        quant_ctx=quant_ctx,
    )
    return network.add_elementwise(hidden, ff, trt.ElementWiseOperation.SUM).get_output(0)


def _add_encoder(
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    attention_mask: trt.ITensor,
    weights: WeightDict,
    *,
    raw: dict[str, Any],
    seq_len: int,
    eps_t: trt.ITensor,
    precision: str,
    fp32_layers: frozenset[int],
    quant_ctx=None,
) -> trt.ITensor:
    hidden_size = int(raw.get("d_model", 256))
    num_heads = int(raw.get("num_heads", 4))
    head_dim = int(raw.get("d_kv", hidden_size // num_heads))
    d_ff = int(raw.get("d_ff", 1024))
    num_layers = int(raw.get("num_layers", 4))
    rel_bias = weights.get("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    enc_mask = _make_encoder_mask(
        network,
        attention_mask,
        seq_len=seq_len,
        num_heads=num_heads,
        rel_bias=rel_bias,
        num_buckets=int(raw.get("relative_attention_num_buckets", 32)),
        max_distance=int(raw.get("relative_attention_max_distance", 128)),
    )
    for layer_idx in range(num_layers):
        layer_precision = "fp32" if precision == "fp16" and layer_idx in fp32_layers else precision
        layer_dtype = trt.float16 if layer_precision == "fp16" else trt.float32
        if hidden.dtype != layer_dtype:
            hidden = network.add_cast(hidden, layer_dtype).get_output(0)
        pfx = f"encoder.block.{layer_idx}"
        norm = graph_ops.add_rms_norm(
            network,
            hidden,
            hidden_size,
            weights[f"{pfx}.layer.0.layer_norm.weight"],
            eps_t,
            dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
        )
        attn = _add_t5_attention_rows(
            network,
            norm,
            weights,
            prefix=f"{pfx}.layer.0.SelfAttention",
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            q_seq=seq_len,
            mask=enc_mask,
            quant_ctx=quant_ctx,
        )
        hidden = network.add_elementwise(hidden, attn, trt.ElementWiseOperation.SUM).get_output(0)
        hidden = _add_t5_ffn(
            network,
            hidden,
            weights,
            prefix=f"{pfx}.layer.1",
            hidden_size=hidden_size,
            d_ff=d_ff,
            eps_t=eps_t,
            quant_ctx=quant_ctx,
        )
    return graph_ops.add_rms_norm(
        network,
        hidden,
        hidden_size,
        weights["encoder.final_layer_norm.weight"],
        eps_t,
        dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
    )


def _add_decoder(
    network: trt.INetworkDefinition,
    encoder_hidden: trt.ITensor,
    encoder_mask: trt.ITensor,
    weights: WeightDict,
    *,
    raw: dict[str, Any],
    seq_len: int,
    eps_t: trt.ITensor,
    precision: str,
    fp32_layers: frozenset[int],
    encoder_layer_count: int,
    quant_ctx=None,
) -> trt.ITensor:
    hidden_size = int(raw.get("d_model", 256))
    num_heads = int(raw.get("num_heads", 4))
    head_dim = int(raw.get("d_kv", hidden_size // num_heads))
    d_ff = int(raw.get("d_ff", 1024))
    num_layers = int(raw.get("num_decoder_layers", raw.get("num_layers", 4)))
    shared = graph_ops.add_constant(
        network, tuple(weights["shared.weight"].shape), weights["shared.weight"], dtype=np.float32
    )
    token_id = graph_ops.add_constant(network, (1,), np.array([0], dtype=np.int32), dtype=np.int32)
    hidden = network.add_gather(shared, token_id, 0).get_output(0)

    one_mask = graph_ops.add_constant(
        network,
        (1, num_heads, 1, 1),
        np.zeros((1, num_heads, 1, 1), dtype=np.float32),
        dtype=np.float32,
    )
    cross_mask = _make_encoder_mask(
        network,
        encoder_mask,
        seq_len=seq_len,
        num_heads=num_heads,
        rel_bias=None,
        num_buckets=int(raw.get("relative_attention_num_buckets", 32)),
        max_distance=int(raw.get("relative_attention_max_distance", 128)),
    )
    cross_mask_slice = network.add_slice(
        cross_mask, start=(0, 0, 0, 0), shape=(1, num_heads, 1, seq_len), stride=(1, 1, 1, 1)
    ).get_output(0)

    for layer_idx in range(num_layers):
        selector = encoder_layer_count + layer_idx
        layer_precision = "fp32" if precision == "fp16" and selector in fp32_layers else precision
        layer_dtype = trt.float16 if layer_precision == "fp16" else trt.float32
        if hidden.dtype != layer_dtype:
            hidden = network.add_cast(hidden, layer_dtype).get_output(0)
        pfx = f"decoder.block.{layer_idx}"
        norm = graph_ops.add_rms_norm(
            network,
            hidden,
            hidden_size,
            weights[f"{pfx}.layer.0.layer_norm.weight"],
            eps_t,
            dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
        )
        attn = _add_t5_attention_rows(
            network,
            norm,
            weights,
            prefix=f"{pfx}.layer.0.SelfAttention",
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            q_seq=1,
            mask=one_mask,
            quant_ctx=quant_ctx,
        )
        hidden = network.add_elementwise(hidden, attn, trt.ElementWiseOperation.SUM).get_output(0)
        norm = graph_ops.add_rms_norm(
            network,
            hidden,
            hidden_size,
            weights[f"{pfx}.layer.1.layer_norm.weight"],
            eps_t,
            dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
        )
        cross = _add_t5_attention_rows(
            network,
            norm,
            weights,
            prefix=f"{pfx}.layer.1.EncDecAttention",
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            q_seq=1,
            kv=encoder_hidden,
            kv_seq=seq_len,
            mask=cross_mask_slice,
            quant_ctx=quant_ctx,
        )
        hidden = network.add_elementwise(hidden, cross, trt.ElementWiseOperation.SUM).get_output(0)
        hidden = _add_t5_ffn(
            network,
            hidden,
            weights,
            prefix=f"{pfx}.layer.2",
            hidden_size=hidden_size,
            d_ff=d_ff,
            eps_t=eps_t,
            quant_ctx=quant_ctx,
        )
    return graph_ops.add_rms_norm(
        network,
        hidden,
        hidden_size,
        weights["decoder.final_layer_norm.weight"],
        eps_t,
        dtype=(np.float16 if hidden.dtype == trt.float16 else np.float32),
    )


def _build_chronos_network(
    config: ModelConfig,
    weights: WeightDict,
    *,
    precision: str,
    verbose: bool,
    quant_ctx=None,
) -> bytes:
    raw = config.raw
    chronos = _chronos_raw_config(config)
    context_length = _first_positive_int(
        chronos, ("context_length", "input_length", "max_context_length"), 2048
    )
    patch_size = int(chronos.get("input_patch_size", 16))
    patch_stride = int(chronos.get("input_patch_stride", patch_size))
    if patch_size != patch_stride:
        raise NotImplementedError(
            "Chronos-Bolt native TRT builder requires non-overlapping input patches"
        )
    num_patches = context_length // patch_size
    seq_len = num_patches + (1 if bool(chronos.get("use_reg_token", False)) else 0)
    hidden_size = int(raw.get("d_model", 256))
    num_encoder_layers = int(raw.get("num_layers", 4))
    num_decoder_layers = int(raw.get("num_decoder_layers", num_encoder_layers))
    input_selector = num_encoder_layers + num_decoder_layers
    output_selector = input_selector + 1
    decoder_self_qk_selector = input_selector + 4
    fp32_layers = frozenset(int(layer) for layer in raw.get("_fp32_layers", ()))
    invalid_fp32_layers = sorted(
        layer for layer in fp32_layers if layer < 0 or layer > decoder_self_qk_selector
    )
    if invalid_fp32_layers:
        raise ValueError(
            f"fp32_layers contains out-of-range Chronos-Bolt selectors: {invalid_fp32_layers}"
        )
    prediction_length = int(chronos.get("prediction_length", 64))
    num_quantiles = len(chronos.get("quantiles", []))

    builder, network = create_network(verbose=verbose)
    context = network.add_input("context", trt.float32, (1, context_length))
    finite = _is_finite(network, context)
    mask = network.add_cast(finite, trt.float32).get_output(0)
    context_zero = network.add_select(
        finite,
        context,
        add_scalar(network, (1, context_length), 0.0),
    ).get_output(0)

    denom = network.add_reduce(mask, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True).get_output(0)
    denom = network.add_elementwise(
        denom, add_scalar(network, (1, 1), 1.0), trt.ElementWiseOperation.MAX
    ).get_output(0)
    loc = network.add_reduce(
        context_zero, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
    ).get_output(0)
    loc = network.add_elementwise(loc, denom, trt.ElementWiseOperation.DIV).get_output(0)
    centered = network.add_elementwise(context_zero, loc, trt.ElementWiseOperation.SUB).get_output(
        0
    )
    centered = network.add_elementwise(centered, mask, trt.ElementWiseOperation.PROD).get_output(0)
    var = network.add_reduce(
        network.add_elementwise(centered, centered, trt.ElementWiseOperation.PROD).get_output(0),
        trt.ReduceOperation.SUM,
        1 << 1,
        keep_dims=True,
    ).get_output(0)
    var = network.add_elementwise(var, denom, trt.ElementWiseOperation.DIV).get_output(0)
    scale = network.add_unary(var, trt.UnaryOperation.SQRT).get_output(0)
    scale = network.add_elementwise(
        scale, add_scalar(network, (1, 1), 1.0e-5), trt.ElementWiseOperation.MAX
    ).get_output(0)
    normalized = network.add_elementwise(centered, scale, trt.ElementWiseOperation.DIV).get_output(
        0
    )

    norm3 = network.add_shuffle(normalized)
    norm3.reshape_dims = (1, context_length, 1)
    patches = add_patchify(
        network,
        norm3.get_output(0),
        context_length=context_length,
        channels=1,
        patch_length=patch_size,
        patch_stride=patch_stride,
        num_patches=num_patches,
    )
    patches = network.add_shuffle(patches).get_output(0)
    mask3 = network.add_shuffle(mask)
    mask3.reshape_dims = (1, context_length, 1)
    patch_mask = add_patchify(
        network,
        mask3.get_output(0),
        context_length=context_length,
        channels=1,
        patch_length=patch_size,
        patch_stride=patch_stride,
        num_patches=num_patches,
    )
    patch_mask = network.add_shuffle(patch_mask).get_output(0)
    patch_mask_sum = network.add_reduce(
        patch_mask, trt.ReduceOperation.SUM, 1 << 3, keep_dims=False
    ).get_output(0)
    patch_mask_flat = network.add_shuffle(patch_mask_sum)
    patch_mask_flat.reshape_dims = (1, num_patches)
    attention_mask = network.add_elementwise(
        patch_mask_flat.get_output(0),
        add_scalar(network, (1, num_patches), 0.0),
        trt.ElementWiseOperation.GREATER,
    ).get_output(0)
    attention_mask = network.add_cast(attention_mask, trt.float32).get_output(0)

    cat = network.add_concatenation([patches, patch_mask])
    cat.axis = 3
    emb = _add_residual_block(
        network,
        cat.get_output(0),
        weights,
        prefix="input_patch_embedding",
        precision=("fp32" if precision == "fp16" and input_selector in fp32_layers else precision),
        activation=str(raw.get("dense_act_fn", "relu")).lower(),
    )
    emb2 = network.add_shuffle(emb)
    emb2.reshape_dims = (num_patches, hidden_size)
    emb = emb2.get_output(0)

    if bool(chronos.get("use_reg_token", False)):
        reg_dtype = np.float16 if emb.dtype == trt.float16 else np.float32
        reg = weights["shared.weight"][1:2, :].reshape(1, hidden_size).astype(reg_dtype)
        reg_t = graph_ops.add_constant(network, (1, hidden_size), reg, dtype=reg_dtype)
        cat_emb = network.add_concatenation([emb, reg_t])
        cat_emb.axis = 0
        emb = cat_emb.get_output(0)
        one = graph_ops.add_constant(
            network, (1, 1), np.ones((1, 1), dtype=np.float32), dtype=np.float32
        )
        cat_mask = network.add_concatenation([attention_mask, one])
        cat_mask.axis = 1
        attention_mask = cat_mask.get_output(0)

    eps_t = graph_ops.add_constant(
        network,
        (1, 1),
        np.array([float(raw.get("layer_norm_epsilon", 1.0e-6))], dtype=np.float32),
        dtype=np.float32,
    )
    encoder_hidden = _add_encoder(
        network,
        emb,
        attention_mask,
        weights,
        raw=raw,
        seq_len=seq_len,
        eps_t=eps_t,
        precision=precision,
        fp32_layers=fp32_layers,
        quant_ctx=quant_ctx,
    )
    decoder_hidden = _add_decoder(
        network,
        encoder_hidden,
        attention_mask,
        weights,
        raw=raw,
        seq_len=seq_len,
        eps_t=eps_t,
        precision=precision,
        fp32_layers=fp32_layers,
        encoder_layer_count=num_encoder_layers,
        quant_ctx=quant_ctx,
    )
    preds = _add_residual_block(
        network,
        decoder_hidden,
        weights,
        prefix="output_patch_embedding",
        precision=("fp32" if precision == "fp16" and output_selector in fp32_layers else precision),
        activation=str(raw.get("dense_act_fn", "relu")).lower(),
    )
    pred_shuf = network.add_shuffle(preds)
    pred_shuf.reshape_dims = (1, num_quantiles, prediction_length)
    pred_t = pred_shuf.get_output(0)
    if pred_t.dtype != trt.float32:
        pred_t = network.add_cast(pred_t, trt.float32).get_output(0)
    scale3 = network.add_shuffle(scale)
    scale3.reshape_dims = (1, 1, 1)
    loc3 = network.add_shuffle(loc)
    loc3.reshape_dims = (1, 1, 1)
    pred_t = network.add_elementwise(
        pred_t, scale3.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)
    pred_t = network.add_elementwise(
        pred_t, loc3.get_output(0), trt.ElementWiseOperation.SUM
    ).get_output(0)
    add_named_output(network, pred_t, "quantile_preds")

    return build_serialized_network(
        builder,
        network,
        precision=precision,
        verbose=verbose,
        tag="chronos_bolt",
        quant_ctx=quant_ctx,
    )


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one Chronos-Bolt bundle without shared model orchestration."""
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Chronos-Bolt does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("chronos_bolt does not support max_prefill_tokens")
    if request.dynamic_kv_cache:
        raise NotImplementedError("chronos_bolt does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("chronos_bolt does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("chronos_bolt does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("chronos_bolt does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("chronos_bolt does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "series_to_quantile_forecast":
        raise ValueError("Chronos-Bolt supports only series_to_quantile_forecast")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    raw = config.raw
    chronos = raw.get("chronos_config")
    architectures = raw.get("architectures") or []
    if not isinstance(chronos, dict) or "ChronosBoltModelForForecasting" not in architectures:
        raise ValueError("Chronos-Bolt requires a ChronosBoltModelForForecasting checkpoint")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError(
            f"Chronos-Bolt supports precision 'fp32' or 'fp16'; got {request.precision!r}"
        )
    if request.max_sequence_length is not None:
        raise ValueError("Chronos-Bolt derives context_length from its checkpoint")
    quantization = None if request.quantization in {None, "none"} else request.quantization
    if quantization not in {None, "fp8"}:
        raise NotImplementedError(
            f"Chronos-Bolt supports quantization fp8 or none; got {request.quantization!r}"
        )
    if quantization == "fp8" and request.fp32_layers:
        raise NotImplementedError("Chronos-Bolt FP8 does not support fp32_layers")
    if request.tensor_parallel_size not in {1, 2, 4, 8}:
        raise ValueError("Chronos-Bolt tensor_parallel_size must be 1, 2, 4, or 8")

    raw["_fp32_layers"] = sorted(set(request.fp32_layers))
    encoder_layers = int(raw.get("num_layers", 4))
    # Weights load in fp32 for every precision; the graph casts them to the work type.
    weights = _load_all_tensors(
        model_dir,
        precision="fp32",
        fp32_layers=tuple(raw["_fp32_layers"]),
        num_encoder_layers=encoder_layers,
        num_decoder_layers=int(raw.get("num_decoder_layers", encoder_layers)),
    )
    quant_ctx = None
    if quantization == "fp8":
        if "quantization_config" in raw or (model_dir / "hf_quant_config.json").is_file():
            raise ValueError("fp8 self-quantization needs the original, unquantized checkpoint")
        quant_ctx = calibrate_chronos_bolt(raw, weights, "fp8", precision=precision)
    plan = _build_chronos_network(
        config,
        weights,
        precision=precision,
        verbose=request.verbose,
        quant_ctx=quant_ctx,
    )
    context_length = _first_positive_int(
        chronos,
        ("context_length", "input_length", "max_context_length"),
        2048,
    )
    prediction_length = _first_positive_int(
        chronos,
        ("prediction_length", "forecast_length", "horizon_length"),
        0,
    )
    quantiles = chronos.get("quantiles")
    if prediction_length <= 0 or not isinstance(quantiles, list) or not quantiles:
        raise ValueError("Chronos-Bolt checkpoint must declare prediction_length and quantiles")

    writer.set_header(family="chronos_bolt", task=request.task, backend=request.backend)
    if request.tensor_parallel_size == 1:
        writer.add_bytes("engine.plan", plan)
    else:
        for rank in range(request.tensor_parallel_size):
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "context_length": context_length,
            "prediction_length": prediction_length,
            "quantiles": [float(value) for value in quantiles],
            "tensor_parallel_size": request.tensor_parallel_size,
        },
    )
