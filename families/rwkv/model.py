# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RWKV family plugin -- Linear Attention / Recurrent model.

RWKV replaces transformer attention with a linear attention WKV mechanism
that operates recurrently at inference time. Each layer has two blocks:
  1. Time-Mixing (attention replacement):
     time-shift blending + R/K/V projections + WKV recurrence + sigmoid
     gating + output projection
  2. Channel-Mixing (FFN replacement):
     time-shift blending + key projection + squared ReLU + receptance
     gating + value projection

No attention mask, no position IDs, no KV cache -- pure recurrent with
5 state tensors per layer:
  - attn_state:  [hidden_size]  previous token hidden for time-mixing shift
  - ff_state:    [hidden_size]  previous token hidden for channel-mixing shift
  - num_state:   [hidden_size]  WKV numerator accumulator
  - den_state:   [hidden_size]  WKV denominator accumulator
  - max_state:   [hidden_size]  WKV max value tracker (numerical stability)

Weight key mapping (HF -> canonical):
  rwkv.embeddings.weight              -> embedding [vocab, hidden]
  rwkv.blocks.{i}.ln1.weight          -> layer.{i}.attn_norm [hidden]
  rwkv.blocks.{i}.ln1.bias            -> layer.{i}.attn_norm_beta [hidden]
  rwkv.blocks.{i}.ln2.weight          -> layer.{i}.ffn_norm [hidden]
  rwkv.blocks.{i}.ln2.bias            -> layer.{i}.ffn_norm_beta [hidden]
  rwkv.blocks.{i}.attention.time_decay -> layer.{i}.time_decay [hidden]
  rwkv.blocks.{i}.attention.time_first -> layer.{i}.time_first [hidden]
  rwkv.blocks.{i}.attention.time_mix_key -> layer.{i}.time_mix_key [hidden]
  rwkv.blocks.{i}.attention.time_mix_value -> layer.{i}.time_mix_value [hidden]
  rwkv.blocks.{i}.attention.time_mix_receptance -> layer.{i}.time_mix_receptance [hidden]
  rwkv.blocks.{i}.attention.key.weight -> layer.{i}.w_attn_k [hidden, hidden]
  rwkv.blocks.{i}.attention.value.weight -> layer.{i}.w_attn_v [hidden, hidden]
  rwkv.blocks.{i}.attention.receptance.weight -> layer.{i}.w_attn_r [hidden, hidden]
  rwkv.blocks.{i}.attention.output.weight -> layer.{i}.w_attn_o [hidden, hidden]
  rwkv.blocks.{i}.feed_forward.time_mix_key -> layer.{i}.time_mix_ffn_key [hidden]
  rwkv.blocks.{i}.feed_forward.time_mix_receptance -> layer.{i}.time_mix_ffn_receptance [hidden]
  rwkv.blocks.{i}.feed_forward.key.weight -> layer.{i}.w_ffn_k [intermediate, hidden]
  rwkv.blocks.{i}.feed_forward.value.weight -> layer.{i}.w_ffn_v [hidden, intermediate]
  rwkv.blocks.{i}.feed_forward.receptance.weight -> layer.{i}.w_ffn_r [hidden, hidden]
  rwkv.ln_out.weight                   -> final_norm [hidden]
  rwkv.ln_out.bias                     -> final_norm_beta [hidden]
  head.weight (or tied)                -> w_lm_head [hidden, vocab]
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import sys
from pathlib import Path

import numpy as np
import tensorrt as trt

from .config import ModelConfig
from .parallel import ParallelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_torch_checkpoint,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from . import graph_ops
from . import wkv_rows
from .parallel import normalize_parallel_config


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _RwkvModel:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
    ) -> WeightDict:
        """Load RWKV weights from safetensors."""
        model_dir_path = Path(model_dir)
        readers = _open_torch_checkpoint(model_dir_path)

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        intermediate = config.raw.get("intermediate_size", hidden * 4)

        weights = WeightDict()

        # Detect HF key prefix: "rwkv." (transformers) or "backbone." (older)
        if _has_tensor(readers, "rwkv.embeddings.weight"):
            embed_key = "rwkv.embeddings.weight"
            block_prefix = "rwkv.blocks"
            attn_key = "attention"
            ffn_key = "feed_forward"
            final_norm_key = "rwkv.ln_out.weight"
            final_norm_bias_key = "rwkv.ln_out.bias"
        elif _has_tensor(readers, "backbone.embeddings.weight"):
            embed_key = "backbone.embeddings.weight"
            block_prefix = "backbone.blocks"
            attn_key = "att"
            ffn_key = "ffn"
            final_norm_key = "backbone.norm_f.weight"
            final_norm_bias_key = "backbone.norm_f.bias"
        else:
            raise ValueError(
                "Cannot detect RWKV weight key prefix. Expected "
                "'rwkv.embeddings.weight' or 'backbone.embeddings.weight'"
            )

        # Embedding
        embedding = _load_tensor(readers, embed_key)
        assert embedding.shape == (vocab, hidden), (
            f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
        )
        weights["embedding"] = embedding.astype(np.float32)

        # Pre-layer norm (block 0 only in some RWKV-4 variants)
        pre_ln_key = f"{block_prefix}.0.pre_ln.weight"
        if _has_tensor(readers, pre_ln_key):
            weights["pre_ln_weight"] = _load_tensor(readers, pre_ln_key).astype(np.float32)
            weights["pre_ln_bias"] = _load_tensor(readers, f"{block_prefix}.0.pre_ln.bias").astype(
                np.float32
            )

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            hf_block = f"{block_prefix}.{layer_idx}"

            # LayerNorm 1 (before time-mixing)
            weights[f"{prefix}.attn_norm"] = _load_tensor(readers, f"{hf_block}.ln1.weight").astype(
                np.float32
            )
            weights[f"{prefix}.attn_norm_beta"] = _load_tensor(
                readers, f"{hf_block}.ln1.bias"
            ).astype(np.float32)

            # LayerNorm 2 (before channel-mixing)
            weights[f"{prefix}.ffn_norm"] = _load_tensor(readers, f"{hf_block}.ln2.weight").astype(
                np.float32
            )
            weights[f"{prefix}.ffn_norm_beta"] = _load_tensor(
                readers, f"{hf_block}.ln2.bias"
            ).astype(np.float32)

            # Time-mixing parameters
            # HF stores time_decay in log-space; the model applies -exp(time_decay)
            raw_time_decay = _load_tensor(readers, f"{hf_block}.{attn_key}.time_decay").astype(
                np.float32
            )
            weights[f"{prefix}.time_decay"] = -np.exp(raw_time_decay)
            weights[f"{prefix}.time_first"] = _load_tensor(
                readers, f"{hf_block}.{attn_key}.time_first"
            ).astype(np.float32)
            weights[f"{prefix}.time_mix_key"] = _load_tensor(
                readers, f"{hf_block}.{attn_key}.time_mix_key"
            ).astype(np.float32)
            weights[f"{prefix}.time_mix_value"] = _load_tensor(
                readers, f"{hf_block}.{attn_key}.time_mix_value"
            ).astype(np.float32)
            weights[f"{prefix}.time_mix_receptance"] = _load_tensor(
                readers, f"{hf_block}.{attn_key}.time_mix_receptance"
            ).astype(np.float32)

            # Attention projections (transpose for TRT matmul)
            weights[f"{prefix}.w_attn_k"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{attn_key}.key.weight"), "attn_k"
            )
            weights[f"{prefix}.w_attn_v"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{attn_key}.value.weight"), "attn_v"
            )
            weights[f"{prefix}.w_attn_r"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{attn_key}.receptance.weight"), "attn_r"
            )
            weights[f"{prefix}.w_attn_o"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{attn_key}.output.weight"), "attn_o"
            )

            # Channel-mixing (FFN) parameters
            weights[f"{prefix}.time_mix_ffn_key"] = _load_tensor(
                readers, f"{hf_block}.{ffn_key}.time_mix_key"
            ).astype(np.float32)
            weights[f"{prefix}.time_mix_ffn_receptance"] = _load_tensor(
                readers, f"{hf_block}.{ffn_key}.time_mix_receptance"
            ).astype(np.float32)

            # FFN projections (transpose for TRT matmul)
            weights[f"{prefix}.w_ffn_k"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{ffn_key}.key.weight"), "ffn_k"
            )
            weights[f"{prefix}.w_ffn_v"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{ffn_key}.value.weight"), "ffn_v"
            )
            weights[f"{prefix}.w_ffn_r"] = _transpose_2d(
                _load_tensor(readers, f"{hf_block}.{ffn_key}.receptance.weight"), "ffn_r"
            )

        # Final LayerNorm
        if _has_tensor(readers, final_norm_key):
            weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)
        else:
            weights["final_norm"] = np.ones(hidden, dtype=np.float32)

        if _has_tensor(readers, final_norm_bias_key):
            weights["final_norm_beta"] = _load_tensor(readers, final_norm_bias_key).astype(
                np.float32
            )
        else:
            weights["final_norm_beta"] = np.zeros(hidden, dtype=np.float32)

        # LM head (may be tied to embeddings)
        lm_head_key = "head.weight"
        if _has_tensor(readers, lm_head_key):
            weights["w_lm_head"] = _transpose_2d(_load_tensor(readers, lm_head_key), "lm_head")
        else:
            # Tied embeddings: [vocab, hidden] -> [hidden, vocab]
            weights["w_lm_head"] = _transpose_2d(embedding.copy(), "embedding_tied")

        # Store RWKV-specific dimensions for engine builder
        weights["_intermediate_size"] = intermediate  # type: ignore[assignment]

        return weights

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        precision: str = "fp32",
        quant_ctx=None,
        verbose: bool = False,
        debug_layer_outputs: bool = False,
        parallel_config=None,
        prefill_rows: int | None = None,
    ) -> bytes:
        """Build TRT engine for RWKV linear attention.

        ``prefill_rows`` builds the prefill engine of a split bundle instead:
        ``token_id`` is ``[S]`` with one profile ``1..prefill_rows``, every layer
        mixes the ``S`` rows in one launch (see :mod:`.wkv_rows`), the logits
        come from the last row and the present states are those after it.

        max_cache_length is accepted for the shared build signature but is not used
        by RWKV (recurrent state is constant size regardless of sequence length).

        Engine inputs:
          token_id: int32 [1]
          attn_state_0..N: float32 [1, hidden_size]
          ff_state_0..N: float32 [1, hidden_size]
          num_state_0..N: float32 [1, hidden_size]
          den_state_0..N: float32 [1, hidden_size]
          max_state_0..N: float32 [1, hidden_size]

        Engine outputs:
          logits: float32 [1, vocab]
          present_attn_0..N: float32 [1, hidden_size]
          present_ff_0..N: float32 [1, hidden_size]
          present_num_0..N: float32 [1, hidden_size]
          present_den_0..N: float32 [1, hidden_size]
          present_max_0..N: float32 [1, hidden_size]
        """
        parallel = normalize_parallel_config(parallel_config)
        if prefill_rows is not None and (
            parallel.enabled or debug_layer_outputs or quant_ctx is not None
        ):
            raise NotImplementedError(
                "RWKV prefill engines are single-GPU, unquantized and without debug outputs"
            )
        if prefill_rows is not None and not 1 <= prefill_rows <= wkv_rows.MAX_ROWS:
            raise ValueError(f"RWKV prefill_rows must be in 1..{wkv_rows.MAX_ROWS}")
        if parallel.enabled:
            parallel.validate()
            if quant_ctx is not None:
                raise ValueError("RWKV tensor-parallel builds do not support quantization")
            from .tp_builder import build_rwkv_tp_engine

            return build_rwkv_tp_engine(
                config,
                weights,
                max_cache_length,
                precision=precision,
                quant_ctx=quant_ctx,
                verbose=verbose,
                debug_layer_outputs=debug_layer_outputs,
                parallel_config=parallel,
            )

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        intermediate: int = weights["_intermediate_size"]
        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(f"RWKV supports precision='fp32' or 'fp16', got {precision!r}")

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        if quant_ctx is not None:
            quant_ctx.configure_build(trt_config)

        # -----------------------------------------------------------
        # Inputs
        # -----------------------------------------------------------
        rows = 1 if prefill_rows is None else None
        token_id = network.add_input("token_id", trt.int32, (1 if rows else -1,))
        if prefill_rows is not None:
            profile = builder.create_optimization_profile()
            profile.set_shape(
                "token_id", (1,), (min(PREFILL_OPT_TOKENS, prefill_rows),), (prefill_rows,)
            )
            trt_config.add_optimization_profile(profile)

        attn_state_inputs = []
        ff_state_inputs = []
        num_state_inputs = []
        den_state_inputs = []
        max_state_inputs = []
        for i in range(num_layers):
            attn_s = network.add_input(
                graph_ops.layer_tensor_name("attn_state", i), trt.float32, (1, hidden)
            )
            ff_s = network.add_input(
                graph_ops.layer_tensor_name("ff_state", i), trt.float32, (1, hidden)
            )
            num_s = network.add_input(
                graph_ops.layer_tensor_name("num_state", i), trt.float32, (1, hidden)
            )
            den_s = network.add_input(
                graph_ops.layer_tensor_name("den_state", i), trt.float32, (1, hidden)
            )
            max_s = network.add_input(
                graph_ops.layer_tensor_name("max_state", i), trt.float32, (1, hidden)
            )
            attn_state_inputs.append(attn_s)
            ff_state_inputs.append(ff_s)
            num_state_inputs.append(num_s)
            den_state_inputs.append(den_s)
            max_state_inputs.append(max_s)

        # -----------------------------------------------------------
        # Shared constants
        # -----------------------------------------------------------
        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype
        )

        eps_tensor = graph_ops.add_constant(
            network,
            (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype,
        )

        one_const = graph_ops.add_constant(
            network, (1, 1), np.array([1.0], dtype=work_np_dtype), dtype=work_np_dtype
        )

        # -----------------------------------------------------------
        # Embedding lookup
        # -----------------------------------------------------------
        gather = network.add_gather(embedding_table, token_id, 0)
        hidden_state = gather.get_output(0)  # [1, hidden]
        if hidden_state.dtype != work_trt_dtype:
            hidden_state = network.add_cast(hidden_state, work_trt_dtype).get_output(0)

        # Optional pre-layer norm (some RWKV-4 variants)
        if "pre_ln_weight" in weights:
            hidden_state = graph_ops.add_layer_norm(
                network,
                hidden_state,
                hidden,
                weights["pre_ln_weight"],
                weights["pre_ln_bias"],
                eps_tensor,
                dtype=work_np_dtype,
            )

        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, "debug_embed")

        # -----------------------------------------------------------
        # RWKV layers
        # -----------------------------------------------------------
        present_attn_outputs = []
        present_ff_outputs = []
        present_num_outputs = []
        present_den_outputs = []
        present_max_outputs = []

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            attn_state = attn_state_inputs[layer_idx]
            ff_state = ff_state_inputs[layer_idx]
            if attn_state.dtype != work_trt_dtype:
                attn_state = network.add_cast(attn_state, work_trt_dtype).get_output(0)
            if ff_state.dtype != work_trt_dtype:
                ff_state = network.add_cast(ff_state, work_trt_dtype).get_output(0)

            result = _add_rwkv_layer(
                network=network,
                hidden=hidden_state,
                attn_state_in=attn_state,
                ff_state_in=ff_state,
                num_state_in=num_state_inputs[layer_idx],
                den_state_in=den_state_inputs[layer_idx],
                max_state_in=max_state_inputs[layer_idx],
                eps_tensor=eps_tensor,
                one_const=one_const,
                weights=weights,
                prefix=prefix,
                hidden_size=hidden,
                intermediate_size=intermediate,
                dtype=work_np_dtype,
                quant_ctx=quant_ctx,
                sequence_length=rows,
            )

            hidden_state = result["hidden"]
            present_attn_outputs.append(result["present_attn"])
            present_ff_outputs.append(result["present_ff"])
            present_num_outputs.append(result["present_num"])
            present_den_outputs.append(result["present_den"])
            present_max_outputs.append(result["present_max"])

            if debug_layer_outputs:
                _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")

        if rows is None:
            # Only the last row can affect the next token.
            hidden_state = wkv_rows.last_row(network, hidden_state, hidden)

        # -----------------------------------------------------------
        # Final LayerNorm
        # -----------------------------------------------------------
        hidden_state = graph_ops.add_layer_norm(
            network,
            hidden_state,
            hidden,
            weights["final_norm"],
            weights["final_norm_beta"],
            eps_tensor,
            dtype=work_np_dtype,
        )

        # -----------------------------------------------------------
        # LM head (logits)
        # -----------------------------------------------------------
        logits = graph_ops.add_matmul_rhs_constant(
            network, hidden_state, hidden, vocab, weights["w_lm_head"], dtype=work_np_dtype
        )
        if logits.dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)

        logits.name = "logits"
        network.mark_output(logits)

        # -----------------------------------------------------------
        # Present state outputs
        # -----------------------------------------------------------
        for i in range(num_layers):
            pa = present_attn_outputs[i]
            pf = present_ff_outputs[i]
            pn = present_num_outputs[i]
            pd = present_den_outputs[i]
            pm = present_max_outputs[i]

            if pa.dtype != trt.float32:
                pa = network.add_cast(pa, trt.float32).get_output(0)
            if pf.dtype != trt.float32:
                pf = network.add_cast(pf, trt.float32).get_output(0)
            if pn.dtype != trt.float32:
                pn = network.add_cast(pn, trt.float32).get_output(0)
            if pd.dtype != trt.float32:
                pd = network.add_cast(pd, trt.float32).get_output(0)
            if pm.dtype != trt.float32:
                pm = network.add_cast(pm, trt.float32).get_output(0)

            pa.name = graph_ops.layer_tensor_name("present_attn", i)
            pf.name = graph_ops.layer_tensor_name("present_ff", i)
            pn.name = graph_ops.layer_tensor_name("present_num", i)
            pd.name = graph_ops.layer_tensor_name("present_den", i)
            pm.name = graph_ops.layer_tensor_name("present_max", i)

            network.mark_output(pa)
            network.mark_output(pf)
            network.mark_output(pn)
            network.mark_output(pd)
            network.mark_output(pm)

        # -----------------------------------------------------------
        # Build engine
        # -----------------------------------------------------------
        if verbose:
            print(
                f"[trtmc build] Building RWKV TRT engine ({num_layers} layers, "
                f"hidden={hidden}, intermediate={intermediate}, "
                f"precision={precision}) ...",
                file=sys.stderr,
            )

        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT engine build failed")

        return bytes(plan)


def _mark_debug_output(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    name: str,
) -> None:
    """Mark a tensor as a network output for debug inspection."""
    identity = network.add_identity(tensor)
    cast = network.add_cast(identity.get_output(0), trt.float32)
    out = cast.get_output(0)
    out.name = name
    network.mark_output(out)


def _add_rwkv_layer(
    *,
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    attn_state_in: trt.ITensor,
    ff_state_in: trt.ITensor,
    num_state_in: trt.ITensor,
    den_state_in: trt.ITensor,
    max_state_in: trt.ITensor,
    eps_tensor: trt.ITensor,
    one_const: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    intermediate_size: int,
    dtype: np.dtype = np.float32,
    quant_ctx=None,
    sequence_length: int | None = 1,
) -> dict[str, trt.ITensor]:
    """Add one RWKV layer (time-mixing + channel-mixing) over one row, or ``S`` rows
    when ``sequence_length`` is None.

    ``quant_ctx`` (FP8 builds only) routes the projections it quantizes through Q/DQ;
    every other projection is the unchanged 16/32-bit matmul.

    Returns: {hidden, present_attn, present_ff, present_num, present_den, present_max}
    """

    def _project(inp, in_width, out_width, weight_key, module):
        name = f"{prefix}.{module}"
        if quant_ctx is not None and quant_ctx.should_quantize(name):
            return quant_ctx.matmul(network, inp, name)
        return graph_ops.add_matmul_rhs_constant(
            network, inp, in_width, out_width, weights[f"{prefix}.{weight_key}"], dtype=dtype
        )

    # ================================================================
    # TIME-MIXING BLOCK
    # ================================================================

    # ===== 1. LayerNorm (with bias) =====
    normed_attn = graph_ops.add_layer_norm(
        network,
        hidden,
        hidden_size,
        weights[f"{prefix}.attn_norm"],
        weights[f"{prefix}.attn_norm_beta"],
        eps_tensor,
        dtype=dtype,
    )
    # normed_attn: [1, hidden_size]

    # The normed output before time-shift becomes present_attn for next step
    present_attn = normed_attn
    attn_prev = attn_state_in
    if sequence_length is None:
        # Row t blends with row t - 1; row 0 with the incoming state.
        present_attn = wkv_rows.last_row(network, normed_attn, hidden_size)
        attn_prev = wkv_rows.shifted_rows(network, normed_attn, attn_state_in, hidden_size)

    # ===== 2. Time-shift blending for R, K, V =====
    # For each of R, K, V: blended = mix * normed + (1 - mix) * attn_state_in

    def _time_shift_blend(normed, prev_state, mix_weights_key):
        """Element-wise lerp: mix * normed + (1 - mix) * prev_state."""
        mix = graph_ops.add_constant(
            network, (1, hidden_size), weights[mix_weights_key], dtype=dtype
        )
        one_minus_mix = network.add_elementwise(one_const, mix, trt.ElementWiseOperation.SUB)
        cur_part = network.add_elementwise(normed, mix, trt.ElementWiseOperation.PROD)
        prev_part = network.add_elementwise(
            prev_state, one_minus_mix.get_output(0), trt.ElementWiseOperation.PROD
        )
        blended = network.add_elementwise(
            cur_part.get_output(0), prev_part.get_output(0), trt.ElementWiseOperation.SUM
        )
        return blended.get_output(0)

    xk = _time_shift_blend(normed_attn, attn_prev, f"{prefix}.time_mix_key")
    xv = _time_shift_blend(normed_attn, attn_prev, f"{prefix}.time_mix_value")
    xr = _time_shift_blend(normed_attn, attn_prev, f"{prefix}.time_mix_receptance")

    # ===== 3. Projections =====
    # R = sigmoid(xr @ w_attn_r)
    r_proj = _project(xr, hidden_size, hidden_size, "w_attn_r", "attention.receptance")
    r_gate = network.add_activation(r_proj, trt.ActivationType.SIGMOID)

    # K = xk @ w_attn_k
    k_proj = _project(xk, hidden_size, hidden_size, "w_attn_k", "attention.key")
    # K: [1, hidden_size]

    # V = xv @ w_attn_v
    v_proj = _project(xv, hidden_size, hidden_size, "w_attn_v", "attention.value")
    # V: [1, hidden_size]

    # ===== 4. WKV recurrence (numerically stable) =====
    # The WKV max/exp accumulator remains FP32. It is recurrent across tokens,
    # and reducing it to FP16 compounds error even when projections are FP16.
    k_recur = k_proj
    v_recur = v_proj
    if k_recur.dtype != trt.float32:
        k_recur = network.add_cast(k_recur, trt.float32).get_output(0)
    if v_recur.dtype != trt.float32:
        v_recur = network.add_cast(v_recur, trt.float32).get_output(0)
    time_decay = graph_ops.add_constant(network, (1, hidden_size), weights[f"{prefix}.time_decay"])
    time_first = graph_ops.add_constant(network, (1, hidden_size), weights[f"{prefix}.time_first"])

    def _wkv_step():
        """One row: ``(wkv, num, den, max)`` with the max-shifted exponentials."""
        # decay_plus_max = max_state_in + time_decay
        decay_plus_max = network.add_elementwise(max_state_in, time_decay, trt.ElementWiseOperation.SUM)

        # tf_plus_k = time_first + K
        tf_plus_k = network.add_elementwise(time_first, k_recur, trt.ElementWiseOperation.SUM)

        # ---- WKV output (uses time_first as bonus, NO decay) ----
        # HF: max_for_output = max(max_state, key + time_first)
        # time_decay is ONLY used in the state update, not the output.
        q_out = network.add_elementwise(
            tf_plus_k.get_output(0), max_state_in, trt.ElementWiseOperation.MAX
        )

        # e2 = exp(key + time_first - q)
        tf_k_minus_q = network.add_elementwise(
            tf_plus_k.get_output(0), q_out.get_output(0), trt.ElementWiseOperation.SUB
        )
        exp_tf_k = network.add_unary(tf_k_minus_q.get_output(0), trt.UnaryOperation.EXP)

        # e1 = exp(max_state - q)  (NO time_decay here)
        ms_minus_q = network.add_elementwise(
            max_state_in, q_out.get_output(0), trt.ElementWiseOperation.SUB
        )
        exp_dpm = network.add_unary(ms_minus_q.get_output(0), trt.UnaryOperation.EXP)

        # wkv_num = exp(tf+k-q) * V + exp(dpm-q) * num_state
        term1_num = network.add_elementwise(
            exp_tf_k.get_output(0), v_recur, trt.ElementWiseOperation.PROD
        )
        term2_num = network.add_elementwise(
            exp_dpm.get_output(0), num_state_in, trt.ElementWiseOperation.PROD
        )
        wkv_num = network.add_elementwise(
            term1_num.get_output(0), term2_num.get_output(0), trt.ElementWiseOperation.SUM
        )

        # wkv_den = exp(tf+k-q) + exp(dpm-q) * den_state
        term2_den = network.add_elementwise(
            exp_dpm.get_output(0), den_state_in, trt.ElementWiseOperation.PROD
        )
        wkv_den = network.add_elementwise(
            exp_tf_k.get_output(0), term2_den.get_output(0), trt.ElementWiseOperation.SUM
        )

        # wkv = wkv_num / wkv_den
        wkv = network.add_elementwise(
            wkv_num.get_output(0), wkv_den.get_output(0), trt.ElementWiseOperation.DIV
        )

        # ---- State update (does NOT use time_first) ----
        # q2 = max(K, decay_plus_max)
        q2 = network.add_elementwise(
            k_recur, decay_plus_max.get_output(0), trt.ElementWiseOperation.MAX
        )

        # exp(K - q2)
        k_minus_q2 = network.add_elementwise(k_recur, q2.get_output(0), trt.ElementWiseOperation.SUB)
        exp_k_q2 = network.add_unary(k_minus_q2.get_output(0), trt.UnaryOperation.EXP)

        # exp(decay_plus_max - q2)
        dpm_minus_q2 = network.add_elementwise(
            decay_plus_max.get_output(0), q2.get_output(0), trt.ElementWiseOperation.SUB
        )
        exp_dpm_q2 = network.add_unary(dpm_minus_q2.get_output(0), trt.UnaryOperation.EXP)

        # present_num = exp(K-q2)*V + exp(dpm-q2)*num_state
        st_term1 = network.add_elementwise(
            exp_k_q2.get_output(0), v_recur, trt.ElementWiseOperation.PROD
        )
        st_term2 = network.add_elementwise(
            exp_dpm_q2.get_output(0), num_state_in, trt.ElementWiseOperation.PROD
        )
        present_num = network.add_elementwise(
            st_term1.get_output(0), st_term2.get_output(0), trt.ElementWiseOperation.SUM
        )

        # present_den = exp(K-q2) + exp(dpm-q2)*den_state
        st_den_term2 = network.add_elementwise(
            exp_dpm_q2.get_output(0), den_state_in, trt.ElementWiseOperation.PROD
        )
        present_den = network.add_elementwise(
            exp_k_q2.get_output(0), st_den_term2.get_output(0), trt.ElementWiseOperation.SUM
        )

        # present_max = q2
        present_max = q2.get_output(0)
        return (
            wkv.get_output(0),
            present_num.get_output(0),
            present_den.get_output(0),
            present_max,
        )

    if sequence_length is None:
        wkv_out, present_num, present_den, present_max = wkv_rows.add_wkv_rows(
            network,
            k=k_recur,
            v=v_recur,
            time_decay=time_decay,
            time_first=time_first,
            num_state=num_state_in,
            den_state=den_state_in,
            max_state=max_state_in,
            width=hidden_size,
        )
    else:
        wkv_out, present_num, present_den, present_max = _wkv_step()

    # ===== 5. Gated output + residual =====
    wkv_for_gate = wkv_out
    if wkv_for_gate.dtype != r_gate.get_output(0).dtype:
        wkv_for_gate = network.add_cast(wkv_for_gate, r_gate.get_output(0).dtype).get_output(0)
    gated = network.add_elementwise(
        r_gate.get_output(0), wkv_for_gate, trt.ElementWiseOperation.PROD
    )

    # out_proj: [1, hidden_size] @ w_attn_o -> [1, hidden_size]
    attn_out = _project(
        gated.get_output(0), hidden_size, hidden_size, "w_attn_o", "attention.output"
    )

    # Residual add
    residual_attn = network.add_elementwise(hidden, attn_out, trt.ElementWiseOperation.SUM)
    hidden_after_attn = residual_attn.get_output(0)

    # ================================================================
    # CHANNEL-MIXING (FFN) BLOCK
    # ================================================================

    # ===== 1. LayerNorm =====
    normed_ffn = graph_ops.add_layer_norm(
        network,
        hidden_after_attn,
        hidden_size,
        weights[f"{prefix}.ffn_norm"],
        weights[f"{prefix}.ffn_norm_beta"],
        eps_tensor,
        dtype=dtype,
    )

    # The normed output before time-shift becomes present_ff for next step
    present_ff = normed_ffn
    ff_prev = ff_state_in
    if sequence_length is None:
        present_ff = wkv_rows.last_row(network, normed_ffn, hidden_size)
        ff_prev = wkv_rows.shifted_rows(network, normed_ffn, ff_state_in, hidden_size)

    # ===== 2. Time-shift for key and receptance =====
    xk_ffn = _time_shift_blend(normed_ffn, ff_prev, f"{prefix}.time_mix_ffn_key")
    xr_ffn = _time_shift_blend(normed_ffn, ff_prev, f"{prefix}.time_mix_ffn_receptance")

    # ===== 3. Key projection + squared ReLU =====
    k_ffn = _project(xk_ffn, hidden_size, intermediate_size, "w_ffn_k", "feed_forward.key")
    k_activated = graph_ops.add_activation(network, k_ffn, "squared_relu", dtype=dtype)

    # ===== 4. Receptance gate =====
    r_ffn = _project(xr_ffn, hidden_size, hidden_size, "w_ffn_r", "feed_forward.receptance")
    r_ffn_gate = network.add_activation(r_ffn, trt.ActivationType.SIGMOID)

    # ===== 5. Value projection + gating + residual =====
    kv_ffn = _project(k_activated, intermediate_size, hidden_size, "w_ffn_v", "feed_forward.value")
    gated_ffn = network.add_elementwise(
        r_ffn_gate.get_output(0), kv_ffn, trt.ElementWiseOperation.PROD
    )

    # Residual add
    residual_ffn = network.add_elementwise(
        hidden_after_attn, gated_ffn.get_output(0), trt.ElementWiseOperation.SUM
    )

    return {
        "hidden": residual_ffn.get_output(0),
        "present_attn": present_attn,
        "present_ff": present_ff,
        "present_num": present_num,
        "present_den": present_den,
        "present_max": present_max,
    }


# Optimum rows of the prefill engine.
PREFILL_OPT_TOKENS = 32

_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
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


def _runtime_config(model_dir: Path, config: ModelConfig, **updates) -> dict:
    runtime = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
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
    """Build one RWKV bundle."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("rwkv does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("rwkv does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("rwkv does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("rwkv does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("rwkv does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "text_continuation":
        raise ValueError("rwkv supports only task=text_continuation")

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "rwkv":
        raise ValueError(f"RWKV does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError("RWKV precision must be fp32 or fp16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("RWKV max_sequence_length exceeds checkpoint context capacity")
    quantization = None if request.quantization in {None, "none"} else request.quantization
    if quantization is not None and quantization != "fp8":
        raise NotImplementedError(
            f"RWKV supports quantization fp8 or none; got {request.quantization!r}"
        )
    if quantization is not None and precision != "fp16":
        raise ValueError(f"RWKV FP8 needs precision fp16, got {precision!r}")
    if request.fp32_layers:
        raise NotImplementedError("RWKV does not expose mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("RWKV does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("rwkv does not support max_prefill_tokens")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    if quantization is not None and parallel.enabled:
        raise ValueError("RWKV tensor-parallel builds do not support quantization")
    if quantization is not None:
        from .quantization import refuse_quantized_checkpoint

        refuse_quantized_checkpoint(
            config, _open_torch_checkpoint(model_dir).tensor_map, model_dir=model_dir
        )
    model = _RwkvModel()
    config.raw["_model_dir"] = str(model_dir)
    weights = model.load_weights(str(model_dir), config)
    quant_ctx = None
    if quantization is not None:
        from .quantization import calibrate_rwkv

        quant_ctx = calibrate_rwkv(config, weights, quantization, precision=precision)
    writer.set_header(family="rwkv", task=request.task, backend=request.backend)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            plan = model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                quant_ctx=None,
                verbose=bool(request.verbose),
                debug_layer_outputs=False,
                parallel_config=parallel.for_rank(rank),
            )
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
        layout = "dual_profile"
    else:
        plan = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
        )
        writer.add_bytes("engine.plan", plan)
        layout = "single"
        if quant_ctx is None:
            # A second engine prefills the prompt in chunks; decode keeps the one-row engine.
            writer.add_bytes(
                "prefill.plan",
                model.build_engine(
                    config,
                    weights,
                    max_sequence_length,
                    precision=precision,
                    verbose=bool(request.verbose),
                    prefill_rows=wkv_rows.MAX_ROWS,
                ),
            )
            layout = "split"
    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
            precision=precision,
            max_cache_length=max_sequence_length,
            decoder_engine_layout=layout,
            tensor_parallel_size=parallel.tp_size,
            tensor_parallel_mode="tensor_parallel" if parallel.enabled else "single",
        ),
    )
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
