# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mamba family plugin -- Selective State Space Model (SSM).

Mamba replaces attention entirely with a recurrent SSM block. Key differences:
  - NO attention mask, NO position_id, NO KV cache
  - Instead: conv_state + ssm_state per layer (constant memory per step)
  - Input projection splits into x (SSM path) and z (gate)
  - Causal conv1d with cached state for single-step inference
  - Selective scan: input-dependent discretization of continuous SSM

Architecture per layer (single step):
  1. RMSNorm(hidden) -> in_proj -> split into x, z
  2. Conv1d step: shift conv_state left, append x, depthwise convolve
  3. SiLU activation on convolved x
  4. x_proj -> split into dt, B, C (input-dependent SSM params)
  5. dt_proj: dt_rank -> intermediate (with bias + softplus)
  6. Selective scan: ssm_state = exp(dt*A) * ssm_state + dt*B*x; y = C*ssm_state + D*x
  7. Output: y * silu(z) -> out_proj -> residual add

Weight key mapping:
  HF: backbone.layers.{i}.mixer.in_proj.weight    -> [2*d_inner, d_model]
  HF: backbone.layers.{i}.mixer.conv1d.weight      -> [d_inner, 1, conv_kernel]
  HF: backbone.layers.{i}.mixer.conv1d.bias         -> [d_inner]
  HF: backbone.layers.{i}.mixer.x_proj.weight       -> [dt_rank+2*state_size, d_inner]
  HF: backbone.layers.{i}.mixer.dt_proj.weight      -> [d_inner, dt_rank]
  HF: backbone.layers.{i}.mixer.dt_proj.bias        -> [d_inner]
  HF: backbone.layers.{i}.mixer.A_log               -> [d_inner, state_size]
  HF: backbone.layers.{i}.mixer.D                   -> [d_inner]
  HF: backbone.layers.{i}.mixer.out_proj.weight     -> [d_model, d_inner]
  HF: backbone.layers.{i}.norm.weight               -> [d_model]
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
    _open_safetensors,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from . import graph_ops
from . import scan_rows
from .parallel import normalize_parallel_config


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _MambaModel:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
    ) -> WeightDict:
        """Load Mamba weights from safetensors."""
        model_dir_path = Path(model_dir)
        readers = _open_safetensors(model_dir_path)

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        d_inner = config.raw.get("intermediate_size", config.raw.get("d_inner", hidden * 2))
        state_size = config.raw.get("state_size", 16)
        conv_kernel = config.raw.get("conv_kernel", 4)
        dt_rank = config.raw.get("time_step_rank", 48)

        weights = WeightDict()

        # Embedding
        embedding = _load_tensor(readers, "backbone.embeddings.weight")
        assert embedding.shape == (vocab, hidden), (
            f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
        )
        weights["embedding"] = embedding.astype(np.float32)

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            hf_prefix = f"backbone.layers.{layer_idx}"

            # RMSNorm
            norm = _load_tensor(readers, f"{hf_prefix}.norm.weight")
            weights[f"{prefix}.norm"] = norm.astype(np.float32)

            # in_proj: [2*d_inner, hidden] -> split into x_proj [d_inner, hidden] and z_proj [d_inner, hidden]
            in_proj_raw = _load_tensor(readers, f"{hf_prefix}.mixer.in_proj.weight")
            assert in_proj_raw.shape == (2 * d_inner, hidden), (
                f"in_proj shape {in_proj_raw.shape} != ({2 * d_inner}, {hidden})"
            )
            # Transpose to [hidden, d_inner] for matmul
            weights[f"{prefix}.w_in_x"] = _transpose_2d(
                in_proj_raw[:d_inner, :], "in_proj_x"
            )  # [hidden, d_inner]
            weights[f"{prefix}.w_in_z"] = _transpose_2d(
                in_proj_raw[d_inner:, :], "in_proj_z"
            )  # [hidden, d_inner]
            del in_proj_raw

            # conv1d: [d_inner, 1, conv_kernel] -> flatten to [d_inner, conv_kernel]
            conv1d_weight = _load_tensor(readers, f"{hf_prefix}.mixer.conv1d.weight")
            # Shape: [d_inner, 1, conv_kernel] -> squeeze to [d_inner, conv_kernel]
            conv1d_weight = conv1d_weight.reshape(d_inner, conv_kernel).astype(np.float32)
            weights[f"{prefix}.conv1d_weight"] = conv1d_weight

            conv1d_bias = _load_tensor(readers, f"{hf_prefix}.mixer.conv1d.bias")
            weights[f"{prefix}.conv1d_bias"] = conv1d_bias.astype(np.float32)

            # x_proj: [dt_rank + 2*state_size, d_inner] -- projects x to dt, B, C
            x_proj_raw = _load_tensor(readers, f"{hf_prefix}.mixer.x_proj.weight")
            expected_xproj_rows = dt_rank + 2 * state_size
            assert x_proj_raw.shape == (expected_xproj_rows, d_inner), (
                f"x_proj shape {x_proj_raw.shape} != ({expected_xproj_rows}, {d_inner})"
            )
            # Split into dt_proj_in [dt_rank, d_inner], B_proj [state_size, d_inner], C_proj [state_size, d_inner]
            # Transpose each to [d_inner, out_dim] for matmul
            weights[f"{prefix}.w_dt_in"] = _transpose_2d(
                x_proj_raw[:dt_rank, :], "dt_proj_in"
            )  # [d_inner, dt_rank]
            weights[f"{prefix}.w_B"] = _transpose_2d(
                x_proj_raw[dt_rank : dt_rank + state_size, :], "B_proj"
            )  # [d_inner, state_size]
            weights[f"{prefix}.w_C"] = _transpose_2d(
                x_proj_raw[dt_rank + state_size :, :], "C_proj"
            )  # [d_inner, state_size]
            del x_proj_raw

            # dt_proj: [d_inner, dt_rank] -- projects dt_rank -> d_inner
            dt_proj_raw = _load_tensor(readers, f"{hf_prefix}.mixer.dt_proj.weight")
            assert dt_proj_raw.shape == (d_inner, dt_rank), (
                f"dt_proj shape {dt_proj_raw.shape} != ({d_inner}, {dt_rank})"
            )
            weights[f"{prefix}.w_dt_out"] = _transpose_2d(
                dt_proj_raw, "dt_proj"
            )  # [dt_rank, d_inner]
            del dt_proj_raw

            dt_proj_bias = _load_tensor(readers, f"{hf_prefix}.mixer.dt_proj.bias")
            weights[f"{prefix}.dt_proj_bias"] = dt_proj_bias.astype(np.float32)

            # A_log: [d_inner, state_size] -- compute A = -exp(A_log)
            A_log = _load_tensor(readers, f"{hf_prefix}.mixer.A_log")
            assert A_log.shape == (d_inner, state_size)
            A = -np.exp(A_log.astype(np.float32))
            weights[f"{prefix}.A"] = A  # [d_inner, state_size]

            # D: [d_inner] -- skip connection scalar
            D = _load_tensor(readers, f"{hf_prefix}.mixer.D")
            weights[f"{prefix}.D"] = D.astype(np.float32)

            # out_proj: [hidden, d_inner] -> transpose to [d_inner, hidden]
            out_proj_raw = _load_tensor(readers, f"{hf_prefix}.mixer.out_proj.weight")
            weights[f"{prefix}.w_out"] = _transpose_2d(
                out_proj_raw, "out_proj"
            )  # [d_inner, hidden]
            del out_proj_raw

        # Final norm
        final_norm_key = "backbone.norm_f.weight"
        if _has_tensor(readers, final_norm_key):
            weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)
        else:
            weights["final_norm"] = np.ones(hidden, dtype=np.float32)

        # LM head (tied to embeddings for mamba-130m-hf)
        lm_head_key = "lm_head.weight"
        if _has_tensor(readers, lm_head_key):
            weights["w_lm_head"] = _transpose_2d(_load_tensor(readers, lm_head_key), "lm_head")
        else:
            # Tied embeddings: [vocab, hidden] -> [hidden, vocab]
            weights["w_lm_head"] = _transpose_2d(embedding.copy(), "embedding_tied")

        # Store Mamba-specific dimensions for engine builder
        weights["_d_inner"] = d_inner  # type: ignore[assignment]
        weights["_state_size"] = state_size  # type: ignore[assignment]
        weights["_conv_kernel"] = conv_kernel  # type: ignore[assignment]
        weights["_dt_rank"] = dt_rank  # type: ignore[assignment]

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
        """Build TRT engine for Mamba SSM.

        ``prefill_rows`` builds the prefill engine of a split bundle instead:
        ``token_id`` is ``[S]`` with one profile ``1..prefill_rows``, every layer
        runs its selective scan over the ``S`` rows, the logits come from the
        last row and the present states are those after the last row.

        max_cache_length is accepted for the shared build signature but is not used
        by Mamba (SSM state is constant size regardless of sequence length).

        Engine inputs:
          token_id: int32 [1]
          conv_state_0..N: float32 [1, d_inner * conv_kernel]
          ssm_state_0..N: float32 [1, d_inner * state_size]

        Engine outputs:
          logits: float32 [1, vocab]
          present_conv_0..N: float32 [1, d_inner * conv_kernel]
          present_ssm_0..N: float32 [1, d_inner * state_size]
        """
        parallel = normalize_parallel_config(parallel_config)
        if prefill_rows is not None and (parallel.enabled or debug_layer_outputs):
            raise NotImplementedError("Mamba prefill engines are single-GPU without debug outputs")
        if prefill_rows is not None and not 1 <= prefill_rows <= scan_rows.MAX_ROWS:
            raise ValueError(f"Mamba prefill_rows must be in 1..{scan_rows.MAX_ROWS}")
        if parallel.enabled:
            parallel.validate()
            from .tp_builder import build_mamba_tp_engine

            return build_mamba_tp_engine(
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
        d_inner: int = weights["_d_inner"]
        state_size: int = weights["_state_size"]
        conv_kernel: int = weights["_conv_kernel"]
        dt_rank: int = weights["_dt_rank"]
        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(f"Mamba supports precision='fp32' or 'fp16', got {precision!r}")

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1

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

        conv_state_inputs = []
        ssm_state_inputs = []
        for i in range(num_layers):
            cs = network.add_input(
                graph_ops.layer_tensor_name("conv_state", i), trt.float32, (d_inner, conv_kernel)
            )
            ss = network.add_input(
                graph_ops.layer_tensor_name("ssm_state", i), trt.float32, (d_inner, state_size)
            )
            conv_state_inputs.append(cs)
            ssm_state_inputs.append(ss)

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

        # -----------------------------------------------------------
        # Embedding lookup
        # -----------------------------------------------------------
        gather = network.add_gather(embedding_table, token_id, 0)
        hidden_state = gather.get_output(0)  # [1, hidden]
        if hidden_state.dtype != work_trt_dtype:
            hidden_state = network.add_cast(hidden_state, work_trt_dtype).get_output(0)

        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, "debug_embed")

        # -----------------------------------------------------------
        # Mamba layers
        # -----------------------------------------------------------
        present_conv_outputs = []
        present_ssm_outputs = []

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            conv_state = conv_state_inputs[layer_idx]
            ssm_state = ssm_state_inputs[layer_idx]
            if conv_state.dtype != work_trt_dtype:
                conv_state = network.add_cast(conv_state, work_trt_dtype).get_output(0)

            result = _add_mamba_layer(
                network=network,
                hidden=hidden_state,
                conv_state_in=conv_state,
                ssm_state_in=ssm_state,
                eps_tensor=eps_tensor,
                weights=weights,
                prefix=prefix,
                hidden_size=hidden,
                d_inner=d_inner,
                state_size=state_size,
                conv_kernel=conv_kernel,
                dt_rank=dt_rank,
                dtype=work_np_dtype,
                sequence_length=rows,
            )

            hidden_state = result["hidden"]
            present_conv_outputs.append(result["present_conv"])
            present_ssm_outputs.append(result["present_ssm"])

            if debug_layer_outputs:
                _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")

        if rows is None:
            # Only the last row can affect the next token.
            hidden_state = scan_rows.last_row(network, hidden_state, hidden)

        # -----------------------------------------------------------
        # Final norm
        # -----------------------------------------------------------
        final_norm = weights.get("final_norm")
        if final_norm is not None and len(final_norm) > 0:
            hidden_state = graph_ops.add_rms_norm(
                network, hidden_state, hidden, final_norm, eps_tensor, dtype=work_np_dtype
            )

        # -----------------------------------------------------------
        # LM head (logits)
        # -----------------------------------------------------------
        logits = graph_ops.add_matmul_rhs_constant(
            network, hidden_state, hidden, vocab, weights["w_lm_head"], dtype=work_np_dtype
        )
        # Zero bias
        b_out = np.zeros(vocab, dtype=work_np_dtype)
        logits = graph_ops.add_bias_sum(network, logits, vocab, b_out, dtype=work_np_dtype)
        if logits.dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)

        logits.name = "logits"
        network.mark_output(logits)

        # -----------------------------------------------------------
        # Present conv/ssm state outputs
        # -----------------------------------------------------------
        for i in range(num_layers):
            pc = present_conv_outputs[i]
            ps = present_ssm_outputs[i]
            if pc.dtype != trt.float32:
                pc = network.add_cast(pc, trt.float32).get_output(0)
            if ps.dtype != trt.float32:
                ps = network.add_cast(ps, trt.float32).get_output(0)
            pc.name = graph_ops.layer_tensor_name("present_conv", i)
            ps.name = graph_ops.layer_tensor_name("present_ssm", i)
            network.mark_output(pc)
            network.mark_output(ps)

        # -----------------------------------------------------------
        # Build engine
        # -----------------------------------------------------------
        if verbose:
            print(
                f"[trtmc build] Building Mamba TRT engine ({num_layers} layers, "
                f"hidden={hidden}, d_inner={d_inner}, state_size={state_size}, "
                f"conv_kernel={conv_kernel}, dt_rank={dt_rank}, "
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


def _add_mamba_layer(
    *,
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    eps_tensor: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    d_inner: int,
    state_size: int,
    conv_kernel: int,
    dt_rank: int,
    dtype: np.dtype = np.float32,
    sequence_length: int | None = 1,
) -> dict[str, trt.ITensor]:
    """Add one Mamba SSM layer over one row, or ``S`` rows when ``sequence_length`` is None.

    Returns: {hidden, present_conv, present_ssm}
    """
    # ===== 1. RMSNorm =====
    normed = graph_ops.add_rms_norm(
        network, hidden, hidden_size, weights[f"{prefix}.norm"], eps_tensor, dtype=dtype
    )

    # ===== 2. Input projection: normed -> x, z =====
    # x: [1, d_inner]  (SSM path)
    x = graph_ops.add_matmul_rhs_constant(
        network, normed, hidden_size, d_inner, weights[f"{prefix}.w_in_x"], dtype=dtype
    )
    # z: [1, d_inner]  (gate path)
    z = graph_ops.add_matmul_rhs_constant(
        network, normed, hidden_size, d_inner, weights[f"{prefix}.w_in_z"], dtype=dtype
    )
    if sequence_length is None:
        y, present_conv, present_ssm = _add_mamba_mixer_rows(
            network,
            x,
            weights=weights,
            prefix=prefix,
            conv_state_in=conv_state_in,
            ssm_state_in=ssm_state_in,
            d_inner=d_inner,
            state_size=state_size,
            conv_kernel=conv_kernel,
            dt_rank=dt_rank,
            dtype=dtype,
        )
        if y.dtype != hidden.dtype:
            y = network.add_cast(y, hidden.dtype).get_output(0)
        z_activated = graph_ops.add_activation(network, z, "silu", dtype=dtype)
        gated = network.add_elementwise(y, z_activated, trt.ElementWiseOperation.PROD)
        out = graph_ops.add_matmul_rhs_constant(
            network,
            gated.get_output(0),
            d_inner,
            hidden_size,
            weights[f"{prefix}.w_out"],
            dtype=dtype,
        )
        residual = network.add_elementwise(hidden, out, trt.ElementWiseOperation.SUM)
        return {
            "hidden": residual.get_output(0),
            "present_conv": present_conv,
            "present_ssm": present_ssm,
        }

    # ===== 3. Conv1d step =====
    # conv_state_in: [d_inner, conv_kernel]
    # Shift left: drop column 0, append x as new column
    # New conv_state = [conv_state_in[:, 1:], x^T]

    # x reshaped to [d_inner, 1] for concatenation
    x_col = network.add_shuffle(x)
    x_col.reshape_dims = (d_inner, 1)

    if conv_kernel > 1:
        # Slice conv_state_in[:, 1:] using a slice layer
        # conv_state_in shape: [d_inner, conv_kernel]
        # We want columns [1:conv_kernel] -> shape [d_inner, conv_kernel-1]
        slice_layer = network.add_slice(
            conv_state_in, start=(0, 1), shape=(d_inner, conv_kernel - 1), stride=(1, 1)
        )

        # Concatenate: [d_inner, conv_kernel-1] + [d_inner, 1] = [d_inner, conv_kernel]
        new_conv_state = network.add_concatenation([slice_layer.get_output(0), x_col.get_output(0)])
        new_conv_state.axis = 1
        present_conv = new_conv_state.get_output(0)  # [d_inner, conv_kernel]
    else:
        # conv_kernel == 1: conv_state is just x
        present_conv = x_col.get_output(0)

    # Depthwise convolution: element-wise multiply conv_state by weights, then sum over kernel dim
    # conv1d_weight: [d_inner, conv_kernel]
    # present_conv: [d_inner, conv_kernel]
    # Result: sum(present_conv * conv1d_weight, dim=1) + bias -> [d_inner]

    conv_w = graph_ops.add_constant(
        network, (d_inner, conv_kernel), weights[f"{prefix}.conv1d_weight"], dtype=dtype
    )
    conv_prod = network.add_elementwise(present_conv, conv_w, trt.ElementWiseOperation.PROD)
    # Reduce sum over axis 1 (kernel dim): [d_inner, conv_kernel] -> [d_inner, 1]
    conv_sum = network.add_reduce(
        conv_prod.get_output(0), trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
    )
    # Reshape to [1, d_inner]
    conv_flat = network.add_shuffle(conv_sum.get_output(0))
    conv_flat.reshape_dims = (1, d_inner)

    # Add conv bias
    conv_out = graph_ops.add_bias_sum(
        network, conv_flat.get_output(0), d_inner, weights[f"{prefix}.conv1d_bias"], dtype=dtype
    )

    # SiLU activation on conv output
    conv_activated = graph_ops.add_activation(network, conv_out, "silu", dtype=dtype)
    # conv_activated: [1, d_inner]

    # ===== 4. SSM parameters from x =====
    # x_proj splits into dt, B, C
    # dt_in: [1, dt_rank]
    dt_in = graph_ops.add_matmul_rhs_constant(
        network, conv_activated, d_inner, dt_rank, weights[f"{prefix}.w_dt_in"], dtype=dtype
    )
    # B: [1, state_size]
    B = graph_ops.add_matmul_rhs_constant(
        network, conv_activated, d_inner, state_size, weights[f"{prefix}.w_B"], dtype=dtype
    )
    # C: [1, state_size]
    C = graph_ops.add_matmul_rhs_constant(
        network, conv_activated, d_inner, state_size, weights[f"{prefix}.w_C"], dtype=dtype
    )

    # ===== 5. dt_proj: dt_rank -> d_inner with bias + softplus =====
    dt = graph_ops.add_matmul_rhs_constant(
        network, dt_in, dt_rank, d_inner, weights[f"{prefix}.w_dt_out"], dtype=dtype
    )  # [1, d_inner]
    dt = graph_ops.add_bias_sum(
        network, dt, d_inner, weights[f"{prefix}.dt_proj_bias"], dtype=dtype
    )

    # Softplus and the recurrent scan stay FP32. Real Mamba checkpoints contain
    # A = -exp(A_log) values well outside FP16 range, so casting A would create
    # infinities before the first decode step.
    dt_fp32 = dt
    if dt_fp32.dtype != trt.float32:
        dt_fp32 = network.add_cast(dt_fp32, trt.float32).get_output(0)

    # Softplus: log(1 + exp(x))
    # For numerical stability: softplus(x) = x when x > 20, else log(1+exp(x))
    # In TRT: exp -> add 1 -> log
    dt_exp = network.add_unary(dt_fp32, trt.UnaryOperation.EXP)
    one = graph_ops.add_constant(network, (1, 1), np.array([1.0], dtype=np.float32))
    dt_exp_p1 = network.add_elementwise(dt_exp.get_output(0), one, trt.ElementWiseOperation.SUM)
    dt_softplus = network.add_unary(dt_exp_p1.get_output(0), trt.UnaryOperation.LOG)
    dt_final = dt_softplus.get_output(0)  # [1, d_inner]

    # ===== 6. Selective scan =====
    # A: [d_inner, state_size] (negative, precomputed as -exp(A_log))
    # dt: [1, d_inner]
    # B: [1, state_size]
    # C: [1, state_size]
    # ssm_state_in: [d_inner, state_size]
    # conv_activated (x after conv): [1, d_inner]

    # Discretize A: A_bar = exp(dt * A)
    # dt: [1, d_inner] -> reshape to [d_inner, 1] for broadcasting with A [d_inner, state_size]
    dt_col = network.add_shuffle(dt_final)
    dt_col.reshape_dims = (d_inner, 1)

    A_const = graph_ops.add_constant(network, (d_inner, state_size), weights[f"{prefix}.A"])

    # dt * A: [d_inner, 1] * [d_inner, state_size] -> [d_inner, state_size] (broadcast)
    dtA = network.add_elementwise(dt_col.get_output(0), A_const, trt.ElementWiseOperation.PROD)
    # exp(dt * A)
    A_bar = network.add_unary(dtA.get_output(0), trt.UnaryOperation.EXP)
    # A_bar: [d_inner, state_size]

    # Discretize B: dt_B = dt * B
    # dt: [d_inner, 1], B: [1, state_size] -> broadcast to [d_inner, state_size]
    B_fp32 = B
    if B_fp32.dtype != trt.float32:
        B_fp32 = network.add_cast(B_fp32, trt.float32).get_output(0)
    B_reshape = network.add_shuffle(B_fp32)
    B_reshape.reshape_dims = (1, state_size)
    dt_B = network.add_elementwise(
        dt_col.get_output(0), B_reshape.get_output(0), trt.ElementWiseOperation.PROD
    )
    # dt_B: [d_inner, state_size]

    # x for scan: conv_activated [1, d_inner] -> [d_inner, 1]
    scan_x = conv_activated
    if scan_x.dtype != trt.float32:
        scan_x = network.add_cast(scan_x, trt.float32).get_output(0)
    x_col2 = network.add_shuffle(scan_x)
    x_col2.reshape_dims = (d_inner, 1)

    # dt_B * x: [d_inner, state_size] * [d_inner, 1] -> [d_inner, state_size]
    dtBx = network.add_elementwise(
        dt_B.get_output(0), x_col2.get_output(0), trt.ElementWiseOperation.PROD
    )

    # SSM update: new_ssm = A_bar * old_ssm + dt_B * x
    decay = network.add_elementwise(
        A_bar.get_output(0), ssm_state_in, trt.ElementWiseOperation.PROD
    )
    new_ssm = network.add_elementwise(
        decay.get_output(0), dtBx.get_output(0), trt.ElementWiseOperation.SUM
    )
    present_ssm = new_ssm.get_output(0)  # [d_inner, state_size]

    # Output: y = C * new_ssm  (sum over state_size dim)
    # C: [1, state_size] -> [1, state_size], new_ssm: [d_inner, state_size]
    # We want: for each d in d_inner: y[d] = sum_s(C[s] * new_ssm[d, s])
    # = matmul new_ssm @ C^T
    # new_ssm [d_inner, state_size] @ C^T [state_size, 1] -> [d_inner, 1]
    C_fp32 = C
    if C_fp32.dtype != trt.float32:
        C_fp32 = network.add_cast(C_fp32, trt.float32).get_output(0)
    C_reshape2 = network.add_shuffle(C_fp32)
    C_reshape2.reshape_dims = (state_size, 1)
    y_matmul = network.add_matrix_multiply(
        present_ssm, trt.MatrixOperation.NONE, C_reshape2.get_output(0), trt.MatrixOperation.NONE
    )
    # y_matmul: [d_inner, 1] -> reshape to [1, d_inner]
    y_flat = network.add_shuffle(y_matmul.get_output(0))
    y_flat.reshape_dims = (1, d_inner)

    # D * x (skip connection): D [d_inner] * conv_activated [1, d_inner]
    D_const = graph_ops.add_constant(network, (1, d_inner), weights[f"{prefix}.D"])
    Dx = network.add_elementwise(D_const, scan_x, trt.ElementWiseOperation.PROD)

    # y = y + D*x
    y = network.add_elementwise(
        y_flat.get_output(0), Dx.get_output(0), trt.ElementWiseOperation.SUM
    )
    # y: [1, d_inner]

    # ===== 7. Gate and output =====
    # y * silu(z)
    y_for_gate = y.get_output(0)
    if y_for_gate.dtype != hidden.dtype:
        y_for_gate = network.add_cast(y_for_gate, hidden.dtype).get_output(0)
    z_activated = graph_ops.add_activation(network, z, "silu", dtype=dtype)
    gated = network.add_elementwise(y_for_gate, z_activated, trt.ElementWiseOperation.PROD)

    # out_proj: [1, d_inner] @ [d_inner, hidden] -> [1, hidden]
    out = graph_ops.add_matmul_rhs_constant(
        network, gated.get_output(0), d_inner, hidden_size, weights[f"{prefix}.w_out"], dtype=dtype
    )

    # Residual connection
    residual = network.add_elementwise(hidden, out, trt.ElementWiseOperation.SUM)

    return {
        "hidden": residual.get_output(0),
        "present_conv": present_conv,
        "present_ssm": present_ssm,
    }


def _add_mamba_mixer_rows(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    *,
    weights: WeightDict,
    prefix: str,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    d_inner: int,
    state_size: int,
    conv_kernel: int,
    dt_rank: int,
    dtype: np.dtype,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Conv and selective scan over ``x [S, d_inner]``: ``(y [S, d_inner] FP32, conv, ssm)``.

    Same arithmetic as the one-row layer applied token by token; the scan
    combines the rows as described in :mod:`.scan_rows`.
    """
    prod_op = trt.ElementWiseOperation.PROD

    def fp32(tensor):
        return (
            tensor
            if tensor.dtype == trt.float32
            else network.add_cast(tensor, trt.float32).get_output(0)
        )

    conv_w = graph_ops.add_constant(
        network, (d_inner, conv_kernel), weights[f"{prefix}.conv1d_weight"], dtype=dtype
    )
    conv_columns, present_conv = scan_rows.add_short_conv_rows(
        network,
        columns=scan_rows.shuffle(network, x, transpose=(1, 0)),
        conv_state=conv_state_in,
        weight=conv_w,
        channels=d_inner,
        kernel=conv_kernel,
    )
    conv_out = graph_ops.add_bias_sum(
        network,
        scan_rows.shuffle(network, conv_columns, transpose=(1, 0)),
        d_inner,
        weights[f"{prefix}.conv1d_bias"],
        dtype=dtype,
    )
    activated = graph_ops.add_activation(network, conv_out, "silu", dtype=dtype)  # [S, d]

    dt_in = graph_ops.add_matmul_rhs_constant(
        network, activated, d_inner, dt_rank, weights[f"{prefix}.w_dt_in"], dtype=dtype
    )
    b = graph_ops.add_matmul_rhs_constant(
        network, activated, d_inner, state_size, weights[f"{prefix}.w_B"], dtype=dtype
    )
    c = graph_ops.add_matmul_rhs_constant(
        network, activated, d_inner, state_size, weights[f"{prefix}.w_C"], dtype=dtype
    )
    dt = graph_ops.add_matmul_rhs_constant(
        network, dt_in, dt_rank, d_inner, weights[f"{prefix}.w_dt_out"], dtype=dtype
    )
    dt = fp32(
        graph_ops.add_bias_sum(network, dt, d_inner, weights[f"{prefix}.dt_proj_bias"], dtype=dtype)
    )
    one = graph_ops.add_constant(network, (1, 1), np.array([1.0], dtype=np.float32))
    dt = network.add_unary(
        network.add_elementwise(
            network.add_unary(dt, trt.UnaryOperation.EXP).get_output(0),
            one,
            trt.ElementWiseOperation.SUM,
        ).get_output(0),
        trt.UnaryOperation.LOG,
    ).get_output(0)  # softplus, [S, d]

    dt_3d = scan_rows.shuffle(network, dt, reshape=(-1, d_inner, 1))
    a_const = graph_ops.add_constant(
        network, (1, d_inner, state_size), weights[f"{prefix}.A"].reshape(1, d_inner, state_size)
    )
    decay = network.add_unary(
        network.add_elementwise(dt_3d, a_const, prod_op).get_output(0), trt.UnaryOperation.EXP
    ).get_output(0)  # exp(dt A): [S, d, n]
    x_3d = scan_rows.shuffle(network, fp32(activated), reshape=(-1, d_inner, 1))
    b_3d = scan_rows.shuffle(network, fp32(b), reshape=(-1, 1, state_size))
    update = network.add_elementwise(
        network.add_elementwise(dt_3d, b_3d, prod_op).get_output(0), x_3d, prod_op
    ).get_output(0)  # dt B x: [S, d, n]
    states, present_ssm = scan_rows.add_selective_scan_rows(
        network, decay=decay, update=update, state=ssm_state_in, width=(d_inner, state_size)
    )
    c_3d = scan_rows.shuffle(network, fp32(c), reshape=(-1, 1, state_size))
    y = network.add_reduce(
        network.add_elementwise(states, c_3d, prod_op).get_output(0),
        trt.ReduceOperation.SUM,
        1 << 2,
        keep_dims=False,
    ).get_output(0)  # [S, d]
    d_const = graph_ops.add_constant(network, (1, d_inner), weights[f"{prefix}.D"])
    y = network.add_elementwise(
        y,
        network.add_elementwise(d_const, fp32(activated), prod_op).get_output(0),
        trt.ElementWiseOperation.SUM,
    ).get_output(0)
    return y, present_conv, present_ssm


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
        "state_size": int(config.raw["state_size"]),
        "conv_kernel": int(config.raw["conv_kernel"]),
        "expand": int(config.raw["expand"]),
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
    """Build one Mamba bundle."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("mamba does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("mamba does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("mamba does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("mamba does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("mamba does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "text_continuation":
        raise ValueError("mamba supports only task=text_continuation")

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "mamba":
        raise ValueError(f"Mamba does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError("Mamba precision must be fp32 or fp16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("Mamba max_sequence_length exceeds checkpoint context capacity")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("Mamba has no qualified family-owned quantized build")
    if request.fp32_layers:
        raise NotImplementedError("Mamba does not expose mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Mamba does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mamba does not support max_prefill_tokens")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    model = _MambaModel()
    config.raw["_model_dir"] = str(model_dir)
    weights = model.load_weights(str(model_dir), config)
    writer.set_header(family="mamba", task=request.task, backend=request.backend)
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
            quant_ctx=None,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
        )
        writer.add_bytes("engine.plan", plan)
        # A second engine prefills the prompt in chunks; decode keeps the one-row engine.
        writer.add_bytes(
            "prefill.plan",
            model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                prefill_rows=scan_rows.MAX_ROWS,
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
