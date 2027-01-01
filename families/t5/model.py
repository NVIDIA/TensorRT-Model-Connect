# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5 family plugin -- encoder-decoder seq2seq transformer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
import sys
from pathlib import Path
import numpy as np
import tensorrt as trt
from .checkpoint_mapper import (
    WeightDict,
    _open_safetensors,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from .config import ModelConfig
from . import graph_ops
from .parallel import ParallelConfig, normalize_parallel_config
from .quantization import calibrate_t5_fp8, configure_fp8_build, reject_quantized_checkpoint


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _T5Model:
    def ensure_tokenizer_json(self, model_dir, *, previous_error=None):
        from .tokenizer_json import ensure_tokenizer_json

        return ensure_tokenizer_json(model_dir, previous_error=previous_error)

    def load_weights(self, model_dir, config):
        model_dir_path = Path(model_dir)
        readers = _open_safetensors(model_dir_path)
        raw = config.raw
        hidden = raw.get("d_model", config.hidden_size)
        num_heads = raw.get("num_heads", config.num_attention_heads)
        d_kv = raw.get("d_kv", hidden // num_heads)
        d_ff = raw.get("d_ff", config.intermediate_size)
        num_layers = raw.get("num_layers", config.num_hidden_layers)
        enc_layers = raw.get("num_encoder_layers", num_layers)
        dec_layers = raw.get("num_decoder_layers", num_layers)
        vocab_size = raw.get("vocab_size", config.vocab_size)
        num_buckets = raw.get("relative_attention_num_buckets", 32)
        max_distance = raw.get("relative_attention_max_distance", 128)
        layer_norm_eps = raw.get("layer_norm_epsilon", 1e-6)

        weights = WeightDict()
        weights["_enc_layers"] = enc_layers
        weights["_dec_layers"] = dec_layers
        weights["_num_heads"] = num_heads
        weights["_d_kv"] = d_kv
        weights["_d_ff"] = d_ff
        weights["_hidden"] = hidden
        weights["_vocab_size"] = vocab_size
        weights["_num_buckets"] = num_buckets
        weights["_max_distance"] = max_distance
        weights["_layer_norm_eps"] = layer_norm_eps

        shared_embed = _load_tensor(readers, "shared.weight").astype(np.float32)
        weights["shared_embedding"] = shared_embed

        enc_rel_bias_key = "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        if _has_tensor(readers, enc_rel_bias_key):
            weights["enc_rel_attn_bias"] = _load_tensor(readers, enc_rel_bias_key).astype(
                np.float32
            )

        for i in range(enc_layers):
            hf = f"encoder.block.{i}"
            pfx = f"enc_layer.{i}"
            for proj in ("q", "k", "v", "o"):
                w = _load_tensor(readers, f"{hf}.layer.0.SelfAttention.{proj}.weight")
                weights[f"{pfx}.w_{proj}"] = _transpose_2d(w, f"enc_{proj}")
            weights[f"{pfx}.attn_norm"] = _load_tensor(
                readers, f"{hf}.layer.0.layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.w_fc1"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.layer.1.DenseReluDense.wi.weight"), "enc_fc1"
            )
            weights[f"{pfx}.w_fc2"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.layer.1.DenseReluDense.wo.weight"), "enc_fc2"
            )
            weights[f"{pfx}.ffn_norm"] = _load_tensor(
                readers, f"{hf}.layer.1.layer_norm.weight"
            ).astype(np.float32)

        weights["enc_final_norm"] = _load_tensor(readers, "encoder.final_layer_norm.weight").astype(
            np.float32
        )

        dec_self_rel_bias_key = (
            "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        )
        if _has_tensor(readers, dec_self_rel_bias_key):
            weights["dec_self_rel_attn_bias"] = _load_tensor(readers, dec_self_rel_bias_key).astype(
                np.float32
            )

        dec_cross_rel_bias_key = (
            "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight"
        )
        if _has_tensor(readers, dec_cross_rel_bias_key):
            weights["dec_cross_rel_attn_bias"] = _load_tensor(
                readers, dec_cross_rel_bias_key
            ).astype(np.float32)

        for i in range(dec_layers):
            hf = f"decoder.block.{i}"
            pfx = f"layer.{i}"
            for proj in ("q", "k", "v", "o"):
                w = _load_tensor(readers, f"{hf}.layer.0.SelfAttention.{proj}.weight")
                weights[f"{pfx}.w_{proj}"] = _transpose_2d(w, f"dec_{proj}")
            weights[f"{pfx}.input_norm"] = _load_tensor(
                readers, f"{hf}.layer.0.layer_norm.weight"
            ).astype(np.float32)
            for proj in ("q", "k", "v", "o"):
                w = _load_tensor(readers, f"{hf}.layer.1.EncDecAttention.{proj}.weight")
                weights[f"{pfx}.cross_w_{proj}"] = _transpose_2d(w, f"xattn_{proj}")
            weights[f"{pfx}.cross_attn_norm"] = _load_tensor(
                readers, f"{hf}.layer.1.layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.w_fc1"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.layer.2.DenseReluDense.wi.weight"), "dec_fc1"
            )
            weights[f"{pfx}.w_fc2"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.layer.2.DenseReluDense.wo.weight"), "dec_fc2"
            )
            weights[f"{pfx}.post_attn_norm"] = _load_tensor(
                readers, f"{hf}.layer.2.layer_norm.weight"
            ).astype(np.float32)

        weights["final_norm"] = _load_tensor(readers, "decoder.final_layer_norm.weight").astype(
            np.float32
        )
        if _has_tensor(readers, "lm_head.weight"):
            weights["w_out"] = _transpose_2d(_load_tensor(readers, "lm_head.weight"), "lm_head")
        else:
            weights["w_out"] = _transpose_2d(shared_embed.copy(), "embedding_tied")
        # Original T5 scales the decoder output by d_model**-0.5 before lm_head; T5 v1.1
        # configs disable it with tie_word_embeddings=false. Fold the scale into w_out.
        if raw.get("scale_decoder_outputs", raw.get("tie_word_embeddings", True) is True):
            weights["w_out"] = weights["w_out"] * np.float32(hidden**-0.5)
        return weights

    def build_engine(
        self,
        config,
        weights,
        max_cache_length,
        *,
        verbose=False,
        debug_layer_outputs=False,
        parallel_config=None,
        precision="fp32",
        quant_ctx=None,
    ):
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            if quant_ctx is not None:
                raise NotImplementedError("T5 FP8 builds do not support tensor parallelism")
            if precision != "fp32":
                raise NotImplementedError(
                    "T5 tensor-parallel decoder builds currently require fp32"
                )
            parallel.validate()
            from .decoder_tp_builder import build_t5_tp_decoder_engine

            return build_t5_tp_decoder_engine(
                config,
                weights,
                max_cache_length,
                verbose=verbose,
                debug_layer_outputs=debug_layer_outputs,
                parallel_config=parallel,
            )

        weights["_max_cache_length"] = max_cache_length
        dl = weights["_dec_layers"]
        nh = weights["_num_heads"]
        dkv = weights["_d_kv"]
        dff = weights["_d_ff"]
        h = weights["_hidden"]
        vs = weights["_vocab_size"]
        nb = weights["_num_buckets"]
        md = weights["_max_distance"]
        eps = weights["_layer_norm_eps"]
        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(f"Unsupported T5 precision: {precision}")
        hd = dkv
        asz = nh * hd
        aw = max_cache_length + 1
        msp = max_cache_length
        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        tc = builder.create_builder_config()
        tc.builder_optimization_level = 1
        tc.clear_flag(trt.BuilderFlag.TF32)
        configure_fp8_build(tc, quant_ctx)
        token_id = network.add_input("token_id", trt.int32, (1,))
        position_id = network.add_input("position_id", trt.int32, (1,))
        attn_mask = network.add_input("attention_mask", trt.float32, (1, aw))
        ck_in, cv_in = [], []
        for i in range(dl):
            ck_in.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cache_k", i), trt.float32, (max_cache_length, asz)
                )
            )
            cv_in.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cache_v", i), trt.float32, (max_cache_length, asz)
                )
            )
        xk_in, xv_in = [], []
        for i in range(dl):
            xk_in.append(
                network.add_input(graph_ops.layer_tensor_name("cross_k", i), trt.float32, (msp, h))
            )
            xv_in.append(
                network.add_input(graph_ops.layer_tensor_name("cross_v", i), trt.float32, (msp, h))
            )
        # Encoder attention mask for cross-attention: [msp] float32, 0.0 valid, -1e9 padding
        enc_mask_input = network.add_input("encoder_mask", trt.float32, (msp,))
        enc_mask_reshape = network.add_shuffle(enc_mask_input)
        enc_mask_reshape.reshape_dims = (1, 1, msp)
        enc_mask_3d = enc_mask_reshape.get_output(0)
        if enc_mask_3d.dtype != work_trt_dtype:
            enc_mask_3d = network.add_cast(enc_mask_3d, work_trt_dtype).get_output(0)
        et = graph_ops.add_constant(
            network, (1, 1), np.array([eps], dtype=work_np_dtype), dtype=work_np_dtype
        )
        emb = graph_ops.add_constant(
            network, (vs, h), weights["shared_embedding"], dtype=work_np_dtype
        )
        hs = _as_dtype(network, network.add_gather(emb, token_id, 0).get_output(0), trt.float32)
        ck_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in ck_in
        ]
        cv_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in cv_in
        ]
        xk_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in xk_in
        ]
        xv_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in xv_in
        ]
        attn_mask_work = (
            network.add_cast(attn_mask, work_trt_dtype).get_output(0)
            if attn_mask.dtype != work_trt_dtype
            else attn_mask
        )
        dsrb = weights.get("dec_self_rel_attn_bias")
        dxrb = weights.get("dec_cross_rel_attn_bias")
        if debug_layer_outputs:
            _mark_debug_output(network, hs, "debug_embed")
        pk_out, pv_out = [], []
        for li in range(dl):
            pfx = f"layer.{li}"
            r = _add_t5_decoder_layer(
                network=network,
                hidden=hs,
                cache_k=ck_work[li],
                cache_v=cv_work[li],
                cross_k=xk_work[li],
                cross_v=xv_work[li],
                attention_mask=attn_mask_work,
                position_id=position_id,
                eps_tensor=et,
                weights=weights,
                prefix=pfx,
                hidden_size=h,
                num_heads=nh,
                head_dim=hd,
                attention_size=asz,
                ffn_dim=dff,
                max_cache_length=max_cache_length,
                max_source_positions=msp,
                dec_self_rel_bias=dsrb,
                dec_cross_rel_bias=dxrb,
                num_buckets=nb,
                max_distance=md,
                enc_mask=enc_mask_3d,
                dtype=work_np_dtype,
                quant_ctx=quant_ctx,
            )
            hs = r["hidden"]
            pk_out.append(r["present_k"])
            pv_out.append(r["present_v"])
            if debug_layer_outputs:
                _mark_debug_output(network, hs, f"debug_hidden_{li}")
        hs = graph_ops.add_rms_norm(network, hs, h, weights["final_norm"], et, dtype=work_np_dtype)
        hs = _as_dtype(network, hs, work_trt_dtype)
        logits = graph_ops.add_matmul_rhs_constant(
            network, hs, h, vs, weights["w_out"], dtype=work_np_dtype
        )
        if logits.dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)
        logits.name = "logits"
        network.mark_output(logits)
        for i in range(dl):
            present_k = pk_out[i]
            present_v = pv_out[i]
            if present_k.dtype != trt.float32:
                present_k = network.add_cast(present_k, trt.float32).get_output(0)
                present_v = network.add_cast(present_v, trt.float32).get_output(0)
            present_k.name = graph_ops.layer_tensor_name("present_k", i)
            present_v.name = graph_ops.layer_tensor_name("present_v", i)
            network.mark_output(present_k)
            network.mark_output(present_v)
        if verbose:
            print(
                f"[trtmc build] T5 decoder ({dl}L, h={h}, heads={nh}, "
                f"d_kv={dkv}, ffn={dff}, cache={max_cache_length}, "
                f"precision={precision})",
                file=sys.stderr,
            )
        plan = builder.build_serialized_network(network, tc)
        if plan is None:
            raise RuntimeError("TRT T5 decoder build failed")
        return bytes(plan)

    def build_vision_engine(
        self,
        model_dir,
        config,
        weights,
        *,
        verbose=False,
        precision="fp32",
        quant_ctx=None,
    ):
        return _build_t5_encoder(
            config, weights, verbose=verbose, precision=precision, quant_ctx=quant_ctx
        )

    def get_vl_config(self, config):
        raw = config.raw
        nl = raw.get("num_layers", config.num_hidden_layers)
        return {
            "encoder_layers": raw.get("num_encoder_layers", nl),
            "decoder_layers": raw.get("num_decoder_layers", nl),
            "max_source_positions": raw.get("n_positions", 512),
            "max_target_positions": raw.get("n_positions", 512),
            "has_vision_engine": True,
            "is_encoder_decoder": True,
            "d_kv": raw.get("d_kv", 64),
            "d_ff": raw.get("d_ff", config.intermediate_size),
            "relative_attention_num_buckets": raw.get("relative_attention_num_buckets", 32),
        }


def _project(network, lhs, lhs_width, rhs_width, weights, name, dtype, quant_ctx):
    """Projection ``lhs @ weights[name]``; FP8 Q/DQ when ``quant_ctx`` quantizes ``name``."""
    if quant_ctx is None:
        return graph_ops.add_matmul_rhs_constant(
            network, lhs, lhs_width, rhs_width, weights[name], dtype=dtype
        )
    return quant_ctx.maybe_quantized_matmul(
        network, lhs, lhs_width, rhs_width, weights[name], name, dtype=dtype
    )


def _as_dtype(network, tensor, dtype):
    """Cast only when a T5 precision boundary changes the tensor dtype."""
    if tensor.dtype == dtype:
        return tensor
    return network.add_cast(tensor, dtype).get_output(0)


def _build_t5_encoder(config, weights, *, verbose=False, precision="fp32", quant_ctx=None):
    el = weights["_enc_layers"]
    nh = weights["_num_heads"]
    dkv = weights["_d_kv"]
    dff = weights["_d_ff"]
    h = weights["_hidden"]
    vs = weights["_vocab_size"]
    nb = weights["_num_buckets"]
    md = weights["_max_distance"]
    eps = weights["_layer_norm_eps"]
    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "fp32":
        work_np_dtype, work_trt_dtype = np.float32, trt.float32
    else:
        raise ValueError(f"Unsupported T5 precision: {precision}")
    msl = weights.get("_max_cache_length", config.raw.get("n_positions", 512))
    hd = dkv
    asz = nh * hd
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tc = builder.create_builder_config()
    tc.builder_optimization_level = 1
    tc.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(tc, quant_ctx)
    et = graph_ops.add_constant(
        network, (1, 1), np.array([eps], dtype=work_np_dtype), dtype=work_np_dtype
    )
    ids = network.add_input("input_ids", trt.int32, (msl,))
    # Attention mask: [msl] float32, 0.0 for valid, -1e9 for padding
    enc_attn_mask_input = network.add_input("attention_mask", trt.float32, (msl,))
    # Reshape to [1, 1, msl] for broadcasting with [num_heads, msl, msl] scores
    enc_mask_3d = network.add_shuffle(enc_attn_mask_input)
    enc_mask_3d.reshape_dims = (1, 1, msl)
    enc_mask_broadcast = enc_mask_3d.get_output(0)
    if enc_mask_broadcast.dtype != work_trt_dtype:
        enc_mask_broadcast = network.add_cast(enc_mask_broadcast, work_trt_dtype).get_output(0)
    emb = graph_ops.add_constant(network, (vs, h), weights["shared_embedding"], dtype=work_np_dtype)
    # T5 residuals can exceed FP16 even when all projection inputs are finite.
    hs = _as_dtype(network, network.add_gather(emb, ids, 0).get_output(0), trt.float32)
    rpb = None
    if "enc_rel_attn_bias" in weights:
        bt = weights["enc_rel_attn_bias"]
        bi = graph_ops.make_t5_relative_position_bias(
            num_heads=nh, max_seq_len=msl, num_buckets=nb, max_distance=md
        )
        bv = bt[bi.flatten()].reshape(msl, msl, nh).transpose(2, 0, 1)
        rpb = graph_ops.add_constant(
            network, bv.shape, bv.astype(work_np_dtype), dtype=work_np_dtype
        )
    for li in range(el):
        pfx = f"enc_layer.{li}"
        normed = graph_ops.add_rms_norm(
            network, hs, h, weights[f"{pfx}.attn_norm"], et, dtype=work_np_dtype
        )
        normed = _as_dtype(network, normed, work_trt_dtype)
        attn = _add_t5_enc_sa(
            network,
            normed,
            weights,
            pfx,
            h,
            nh,
            hd,
            asz,
            msl,
            rpb,
            enc_mask_broadcast,
            dtype=work_np_dtype,
            quant_ctx=quant_ctx,
        )
        hs = network.add_elementwise(
            hs, _as_dtype(network, attn, hs.dtype), trt.ElementWiseOperation.SUM
        ).get_output(0)
        fn = graph_ops.add_rms_norm(
            network, hs, h, weights[f"{pfx}.ffn_norm"], et, dtype=work_np_dtype
        )
        fn = _as_dtype(network, fn, work_trt_dtype)
        f1 = _project(network, fn, h, dff, weights, f"{pfx}.w_fc1", work_np_dtype, quant_ctx)
        a = network.add_activation(f1, trt.ActivationType.RELU)
        f2 = _project(
            network,
            _as_dtype(network, a.get_output(0), trt.float32),
            dff,
            h,
            weights,
            f"{pfx}.w_fc2",
            np.float32,
            quant_ctx,
        )
        hs = network.add_elementwise(hs, f2, trt.ElementWiseOperation.SUM).get_output(0)
    hs = graph_ops.add_rms_norm(network, hs, h, weights["enc_final_norm"], et, dtype=work_np_dtype)
    if hs.dtype != trt.float32:
        hs = network.add_cast(hs, trt.float32).get_output(0)
    hs.name = "encoder_output"
    network.mark_output(hs)
    if verbose:
        print(
            f"[trtmc build] T5 encoder ({el}L, h={h}, heads={nh}, "
            f"seq={msl}, precision={precision})",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, tc)
    if plan is None:
        raise RuntimeError("TRT T5 encoder build failed")
    return bytes(plan)


def _add_t5_enc_sa(
    network,
    hidden,
    weights,
    prefix,
    h,
    nh,
    hd,
    asz,
    sl,
    rpb=None,
    attn_mask=None,
    dtype=np.float32,
    quant_ctx=None,
):
    q = _project(network, hidden, h, asz, weights, f"{prefix}.w_q", dtype, quant_ctx)
    k = _project(network, hidden, h, asz, weights, f"{prefix}.w_k", dtype, quant_ctx)
    v = _project(network, hidden, h, asz, weights, f"{prefix}.w_v", dtype, quant_ctx)
    mask = None
    if rpb is not None:
        mask = rpb
        if attn_mask is not None:
            mask = network.add_elementwise(
                mask, attn_mask, trt.ElementWiseOperation.SUM
            ).get_output(0)
        mask_4d = network.add_shuffle(mask)
        mask_4d.reshape_dims = (1, nh, sl, sl)
        mask = mask_4d.get_output(0)
    elif attn_mask is not None:
        mask_4d = network.add_shuffle(attn_mask)
        mask_4d.reshape_dims = (1, 1, 1, sl)
        mask = mask_4d.get_output(0)
    cf = graph_ops.add_attention_from_rows(
        network, q, k, v, num_heads=nh, head_dim=hd, q_seq=sl, kv_seq=sl, mask=mask, scale=1.0
    )
    return _project(network, cf, asz, h, weights, f"{prefix}.w_o", dtype, quant_ctx)


def _add_t5_decoder_layer(
    *,
    network,
    hidden,
    cache_k,
    cache_v,
    cross_k,
    cross_v,
    attention_mask,
    position_id,
    eps_tensor,
    weights,
    prefix,
    hidden_size,
    num_heads,
    head_dim,
    attention_size,
    ffn_dim,
    max_cache_length,
    max_source_positions,
    dec_self_rel_bias,
    dec_cross_rel_bias,
    num_buckets,
    max_distance,
    enc_mask=None,
    dtype=np.float32,
    quant_ctx=None,
):
    h, nh, hd, asz = hidden_size, num_heads, head_dim, attention_size
    aw = max_cache_length + 1
    msp = max_source_positions
    normed = graph_ops.add_rms_norm(
        network, hidden, h, weights[f"{prefix}.input_norm"], eps_tensor, dtype=dtype
    )
    work_trt_dtype = trt.float16 if dtype == np.float16 else trt.float32
    normed = _as_dtype(network, normed, work_trt_dtype)
    q = _project(network, normed, h, asz, weights, f"{prefix}.w_q", dtype, quant_ctx)
    k = _project(network, normed, h, asz, weights, f"{prefix}.w_k", dtype, quant_ctx)
    v = _project(network, normed, h, asz, weights, f"{prefix}.w_v", dtype, quant_ctx)
    present_k, present_v = k, v
    kr = network.add_shuffle(k)
    kr.reshape_dims = (1, asz)
    vr = network.add_shuffle(v)
    vr.reshape_dims = (1, asz)
    ak = network.add_concatenation([cache_k, kr.get_output(0)])
    ak.axis = 0
    av = network.add_concatenation([cache_v, vr.get_output(0)])
    av.axis = 0
    if dec_self_rel_bias is not None:
        bi = _make_t5_causal_buckets(aw, num_buckets, max_distance)
        bv = dec_self_rel_bias[bi.flatten()].reshape(aw, aw, nh).transpose(2, 0, 1)
        bc = graph_ops.add_constant(network, bv.shape, bv.astype(dtype), dtype=dtype)
        br = network.add_gather(bc, position_id, 1)
        m3 = network.add_shuffle(attention_mask)
        m3.reshape_dims = (1, 1, aw)
        mask_3d = network.add_elementwise(
            br.get_output(0), m3.get_output(0), trt.ElementWiseOperation.SUM
        )
        mask_4d = network.add_shuffle(mask_3d.get_output(0))
        mask_4d.reshape_dims = (1, nh, 1, aw)
        self_mask = mask_4d.get_output(0)
    else:
        self_mask = graph_ops.add_2d_mask_to_4d(network, attention_mask)
    cf = graph_ops.add_attention_from_rows(
        network,
        q,
        ak.get_output(0),
        av.get_output(0),
        num_heads=nh,
        head_dim=hd,
        q_seq=1,
        kv_seq=aw,
        mask=self_mask,
        scale=1.0,
    )
    sa = _project(network, cf, asz, h, weights, f"{prefix}.w_o", dtype, quant_ctx)
    psa = network.add_elementwise(
        hidden, _as_dtype(network, sa, hidden.dtype), trt.ElementWiseOperation.SUM
    ).get_output(0)
    cn = graph_ops.add_rms_norm(
        network, psa, h, weights[f"{prefix}.cross_attn_norm"], eps_tensor, dtype=dtype
    )
    cn = _as_dtype(network, cn, work_trt_dtype)
    cq = _project(network, cn, h, asz, weights, f"{prefix}.cross_w_q", dtype, quant_ctx)
    ckp = _project(network, cross_k, h, asz, weights, f"{prefix}.cross_w_k", dtype, quant_ctx)
    cvp = _project(network, cross_v, h, asz, weights, f"{prefix}.cross_w_v", dtype, quant_ctx)
    if dec_cross_rel_bias is not None:
        xbi = _make_t5_cross_buckets(aw, msp, num_buckets, max_distance)
        xbv = dec_cross_rel_bias[xbi.flatten()].reshape(aw, msp, nh).transpose(2, 0, 1)
        xbc = graph_ops.add_constant(network, xbv.shape, xbv.astype(dtype), dtype=dtype)
        xbr = network.add_gather(xbc, position_id, 1)
        cross_mask = xbr.get_output(0)
        if enc_mask is not None:
            cross_mask = network.add_elementwise(
                cross_mask, enc_mask, trt.ElementWiseOperation.SUM
            ).get_output(0)
        cross_mask_4d = network.add_shuffle(cross_mask)
        cross_mask_4d.reshape_dims = (1, nh, 1, msp)
        cross_mask = cross_mask_4d.get_output(0)
    elif enc_mask is not None:
        cross_mask_4d = network.add_shuffle(enc_mask)
        cross_mask_4d.reshape_dims = (1, 1, 1, msp)
        cross_mask = cross_mask_4d.get_output(0)
    else:
        cross_mask = None
    ccf = graph_ops.add_attention_from_rows(
        network,
        cq,
        ckp,
        cvp,
        num_heads=nh,
        head_dim=hd,
        q_seq=1,
        kv_seq=msp,
        mask=cross_mask,
        scale=1.0,
    )
    ca = _project(network, ccf, asz, h, weights, f"{prefix}.cross_w_o", dtype, quant_ctx)
    pca = network.add_elementwise(
        psa, _as_dtype(network, ca, psa.dtype), trt.ElementWiseOperation.SUM
    ).get_output(0)
    fn = graph_ops.add_rms_norm(
        network, pca, h, weights[f"{prefix}.post_attn_norm"], eps_tensor, dtype=dtype
    )
    fn = _as_dtype(network, fn, work_trt_dtype)
    f1 = _project(network, fn, h, ffn_dim, weights, f"{prefix}.w_fc1", dtype, quant_ctx)
    act = network.add_activation(f1, trt.ActivationType.RELU)
    f2 = _project(
        network,
        _as_dtype(network, act.get_output(0), trt.float32),
        ffn_dim,
        h,
        weights,
        f"{prefix}.w_fc2",
        np.float32,
        quant_ctx,
    )
    out = network.add_elementwise(pca, f2, trt.ElementWiseOperation.SUM).get_output(0)
    return {"hidden": out, "present_k": present_k, "present_v": present_v}


def _make_t5_causal_buckets(ml, nb=32, md=128):
    cp = np.arange(ml, dtype=np.int32)[:, None]
    mp = np.arange(ml, dtype=np.int32)[None, :]
    n = np.maximum(-(mp - cp), 0)
    me = nb // 2
    is_s = n < me
    nc = np.maximum(n.astype(np.float32), 1)
    vl = me + (np.log(nc / me) / np.log(md / me) * (nb - me)).astype(np.int32)
    return np.where(is_s, n, np.minimum(vl, nb - 1)).astype(np.int32)


def _make_t5_cross_buckets(ql, kl, nb=32, md=128):
    cp = np.arange(ql, dtype=np.int32)[:, None]
    mp = np.arange(kl, dtype=np.int32)[None, :]
    n = np.maximum(-(mp - cp), 0)
    me = nb // 2
    is_s = n < me
    nc = np.maximum(n.astype(np.float32), 1)
    vl = me + (np.log(nc / me) / np.log(md / me) * (nb - me)).astype(np.int32)
    return np.where(is_s, n, np.minimum(vl, nb - 1)).astype(np.int32)


def _mark_debug_output(network, tensor, name):
    out = tensor
    if out.dtype != trt.float32:
        out = network.add_cast(out, trt.float32).get_output(0)
    out.name = name
    network.mark_output(out)


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
    "source.spm",
    "spiece.model",
)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _runtime_config(model_dir: Path, config: ModelConfig, model: _T5Model, **updates) -> dict:
    runtime = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    runtime.update(model.get_vl_config(config) or {})
    generation_path = model_dir / "generation_config.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        if not isinstance(generation, dict):
            raise ValueError("generation_config.json must contain one JSON object")
        if "eos_token_id" in generation:
            runtime["eos_token_id"] = generation["eos_token_id"]
    runtime.update(updates)
    return runtime


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one T5 encoder-decoder bundle through family-owned code."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("t5 does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("t5 does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("t5 does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("t5 does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("t5 does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "text_generation":
        raise ValueError("t5 supports only task=text_generation")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "t5":
        raise ValueError(f"T5 does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError("T5 precision must be fp32 or fp16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("T5 max_sequence_length exceeds checkpoint context capacity")
    quantization = str(request.quantization or "none").lower()
    if quantization not in {"none", "fp8"}:
        raise NotImplementedError(
            f"T5 supports quantization 'fp8' or none; got quantization={request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError("T5 does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("T5 does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("t5 does not support max_prefill_tokens")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    if parallel.enabled and precision != "fp32":
        raise NotImplementedError("T5 tensor-parallel builds require fp32")
    if parallel.enabled and quantization == "fp8":
        raise NotImplementedError("T5 FP8 quantization does not support tensor parallelism")
    if quantization == "fp8":
        reject_quantized_checkpoint(model_dir, config)
    model = _T5Model()
    config.raw["_model_dir"] = str(model_dir)
    if not (model_dir / "tokenizer.json").is_file():
        model.ensure_tokenizer_json(model_dir)
    weights = model.load_weights(str(model_dir), config)
    quant_ctx = calibrate_t5_fp8(config, weights, graph_ops) if quantization == "fp8" else None
    writer.set_header(family="t5", task=request.task, backend=request.backend)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            plan = model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                debug_layer_outputs=False,
                parallel_config=parallel.for_rank(rank),
            )
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
    else:
        plan = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
            quant_ctx=quant_ctx,
        )
        writer.add_bytes("engine.plan", plan)
    encoder_plan = model.build_vision_engine(
        str(model_dir),
        config,
        weights,
        precision=precision,
        verbose=bool(request.verbose),
        quant_ctx=quant_ctx,
    )
    if encoder_plan is None:
        raise RuntimeError("T5 encoder build returned no engine")
    writer.add_bytes("encoder.plan", encoder_plan)
    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
            model,
            precision=precision,
            max_cache_length=max_sequence_length,
            max_source_positions=max_sequence_length,
            max_target_positions=max_sequence_length,
            decoder_engine_layout="single",
            tensor_parallel_size=parallel.tp_size,
            tensor_parallel_mode="tensor_parallel" if parallel.enabled else "single",
        ),
    )
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
