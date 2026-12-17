# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a GTE-v1.5 bundle.

One engine, one output: the final hidden rows. The pooling that turns them
into an embedding is a single row - ``1_Pooling/config.json`` sets
``pooling_mode_cls_token`` - and it is done in the runtime rather than the
graph, so the graph stays a plain encoder and the pooling contract lives
next to the thing that reports it.

The engine runs at one fixed sequence length and takes the attention mask as
an input. The mask is not decoration: a padded row that is not masked out
attends to every real row and changes their output, [CLS] included, so a
build without it would still produce an embedding of the right shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import config as config_module, encoder_builder, graph as g, rope
from .quantization import calibrate_gte

_SUPPORTED_TASKS = ("text_to_embedding",)

# Masked-out scores are driven to this before the softmax. The reference
# uses the float32 minimum; this is far below any real score and far above
# the point where exp() underflows the subtract-the-max softmax, so the
# padded columns come out as exactly zero weight without putting a value
# near the edge of the format into the graph.
_MASK_FLOOR = -1.0e4

# Work type per build precision. fp16 keeps the int32 inputs and the float32
# output, so the runtime and the bundle do not change.
_WORK_TYPES = {"fp32": np.float32, "fp16": np.float16}


def _open_checkpoint(model_dir: Path) -> dict:
    """Load the safetensors checkpoint this family publishes."""
    try:
        from safetensors.numpy import load_file
    except ImportError as error:  # pragma: no cover - dependency is pinned
        raise RuntimeError("gte needs safetensors to read its checkpoint") from error
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"missing gte checkpoint: {path}")
    weights = load_file(str(path))
    if "new.embeddings.word_embeddings.weight" in weights:
        if "embeddings.word_embeddings.weight" in weights:
            raise ValueError("gte checkpoint contains two encoder roots")
        weights = {key.removeprefix("new."): value for key, value in weights.items()
                   if key.startswith("new.")}
    return weights


def _require_weights(weights: dict) -> None:
    required = ("embeddings.word_embeddings.weight",
                "embeddings.LayerNorm.weight", "embeddings.LayerNorm.bias")
    missing = [key for key in required if key not in weights]
    if missing:
        raise KeyError("gte checkpoint is missing expected tensors: " + ", ".join(missing))


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def _builder(verbose, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    # TF32 caps a matmul graph near 0.99998 cosine by default, which hides
    # real graph error behind a plausible-looking number.
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    return builder, network, config


def build_engine(weights, cfg, *, seq_len, precision="fp32", verbose=False,
                 quant_ctx=None) -> bytes:
    builder, network, config = _builder(verbose, quant_ctx)
    # The work type of the embedding, the projections, the rotary and the
    # attention matmuls. The layer norms, the gelu and the attention softmax
    # run in float32 either way (graph.py), and the engine I/O stays the same.
    work_np = _WORK_TYPES[precision]
    head_dim = cfg["head_dim"]

    input_ids = network.add_input("input_ids", trt.int32, (seq_len,))
    attention_mask = network.add_input("attention_mask", trt.int32, (seq_len,))

    table = np.asarray(weights["embeddings.word_embeddings.weight"], dtype=work_np)
    hidden = network.add_gather(
        g.add_constant(network, table.shape, table, dtype=work_np), input_ids, 0).get_output(0)

    # Multilingual GTE adds token-type row zero; the English v1.5 checkpoint
    # has no token-type table. Preserve that distinction before normalization.
    if cfg.get("type_vocab_size", 0):
        table = np.asarray(weights["embeddings.token_type_embeddings.weight"], dtype=work_np)
        hidden = g.add_sum(network, hidden, g.add_constant(network, (1, cfg["hidden_size"]),
                                                          table[:1], dtype=work_np))
    hidden = g.add_layer_norm(network, hidden, weights["embeddings.LayerNorm.weight"],
                              weights["embeddings.LayerNorm.bias"], cfg["eps"])

    # (1 - mask) * floor, shaped to broadcast over [1, heads, seq, seq]: the
    # mask selects which *keys* may be attended, so it varies along the last
    # axis and is flat along the query axis. It stays float32 at every
    # precision, because the scores it is added to are float32 (graph.py).
    mask_float = network.add_cast(attention_mask, trt.float32).get_output(0)
    keep = network.add_shuffle(mask_float)
    keep.reshape_dims = (1, 1, 1, seq_len)
    ones = g.add_constant(network, (1, 1, 1, 1), np.full((1,), 1.0))
    dropped = network.add_elementwise(ones, keep.get_output(0),
                                      trt.ElementWiseOperation.SUB).get_output(0)
    additive = g.add_product(
        network, dropped,
        g.add_constant(network, (1, 1, 1, 1), np.full((1,), _MASK_FLOOR)))

    cos_table, sin_table = rope.tables(seq_len, head_dim, cfg["rope_theta"],
                                       cfg["rope_scaling_factor"],
                                       linear_factor=cfg.get("rope_linear_factor", 1.0))
    shape = (1, 1, seq_len, head_dim)
    cos = g.add_constant(network, shape, cos_table.reshape(shape), dtype=work_np)
    sin = g.add_constant(network, shape, sin_table.reshape(shape), dtype=work_np)

    hidden = encoder_builder.build_layers(network, hidden, weights, cfg, mask=additive,
                                          cos=cos, sin=sin, dtype=work_np, quant=quant_ctx)
    if hidden.dtype != trt.float32:
        hidden = network.add_cast(hidden, trt.float32).get_output(0)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("gte engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build one GTE-v1.5 bundle."""
    if request.task not in _SUPPORTED_TASKS:
        raise ValueError("gte supports only task=" + ", ".join(_SUPPORTED_TASKS))
    if request.backend not in {"trt", "trt_rtx"}:
        raise ValueError("gte supports only backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("gte does not support dynamic_kv_cache")
    if request.max_batch_size != 1:
        raise NotImplementedError("gte does not support max_batch_size")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("gte does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("gte does not support context parallelism")
    if request.image_height is not None or request.image_width is not None:
        raise NotImplementedError("gte does not take an image")
    if request.video_num_frames is not None:
        raise NotImplementedError("gte does not support video_num_frames")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(
            f"gte supports quantization fp8 or none; got {request.quantization!r}")
    if request.fp32_layers:
        raise NotImplementedError("gte does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("gte does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("gte does not support max_prefill_tokens")

    # fp32 (the default) or fp16. Measured on gte-base-en-v1.5 against the
    # reference on held-out retrieval data (SciFact at 512 tokens, 2WikiMQA at
    # 8192), fp16 keeps the [CLS] cosine at 0.99999 or higher and the same
    # nDCG@10, with no non-finite output. Three parts stay float32 (graph.py):
    # the layer-norm statistics, because they must (the residual before mlp_ln
    # reaches 474 and its squared deviation from the mean, 2.2e+05, overflows
    # fp16; an all-fp16 layer norm drops the cosine to 0.36), the gelu (a wrong fused
    # fp16 kernel on TensorRT 11.1 and B200) and the attention softmax (faster).
    # The fp16 E2E case has its own tolerance (tests/test_e2e.py).
    precision = str(request.precision).lower()
    if precision not in _WORK_TYPES:
        raise NotImplementedError(
            f"gte builds fp32 or fp16; {precision} is not qualified for this family")
    # FP8 is built on the fp16 graph: Dequantize and the quantized matmuls run in
    # fp16, and the parts the fp16 graph keeps in float32 stay float32.
    if request.quantization == "fp8" and precision != "fp16":
        raise NotImplementedError(
            f"gte builds fp8 with --precision fp16 only, not {precision}")

    # Checked before the checkpoint is opened: the request is either
    # buildable or it is not, and that does not depend on the weights.
    if request.max_sequence_length is None:
        raise ValueError("gte needs max_sequence_length: the engine is fixed-length")
    seq_len = int(request.max_sequence_length)
    if seq_len < 2:
        raise ValueError("gte needs room for at least [CLS] and [SEP]")

    model_dir = Path(request.model_dir)
    normalize = _normalize_embedding(model_dir)
    weights = _open_checkpoint(model_dir)
    _require_weights(weights)
    cfg = config_module.resolve(model_dir, weights)

    if seq_len > cfg["max_positions"]:
        # The checkpoint states 8192. The NTK-scaled rotary cache the
        # reference builds happens to run to twice that, but the model was
        # published for 8192 and claiming more is inventing a capability.
        raise NotImplementedError(
            f"gte was trained to {cfg['max_positions']} positions, not {seq_len}")

    # fp8: the projections are quantized from the original checkpoint, so the weights
    # above stay float32 and only the Q/DQ constants of quantized projections are new.
    quant_ctx = None
    if request.quantization == "fp8":
        quant_ctx = calibrate_gte(weights, cfg, "fp8")

    writer.set_header(family="gte", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(
        weights, cfg, seq_len=seq_len, precision=precision, verbose=bool(request.verbose),
        quant_ctx=quant_ctx))
    tokenizer = model_dir / "tokenizer.json"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"missing gte tokenizer: {tokenizer}")
    writer.add_bytes("tokenizer.json", tokenizer.read_bytes())
    writer.add_json(
        "runtime.json",
        {
            "max_sequence_length": seq_len,
            "hidden_size": cfg["hidden_size"],
            "pad_token_id": cfg["pad_token_id"],
            **({"normalize": True} if normalize else {}),
        },
    )


def _normalize_embedding(model_dir: Path) -> bool:
    """Read the published Sentence Transformers pooling/normalization contract."""
    modules = model_dir / "modules.json"
    if not modules.is_file():
        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if config.get("model_type") == "gte":
            raise FileNotFoundError("multilingual gte requires modules.json to define normalization")
        return False
    entries = json.loads(modules.read_text())
    types = [entry["type"].rsplit(".", 1)[-1] for entry in entries]
    if types not in (["Transformer", "Pooling"], ["Transformer", "Pooling", "Normalize"]):
        raise NotImplementedError("gte requires CLS pooling with optional L2 normalization")
    pooling_dir = entries[1].get("path", "1_Pooling")
    if not isinstance(pooling_dir, str) or not pooling_dir:
        raise ValueError("gte requires a relative Pooling module path")
    pooling_dir = Path(pooling_dir)
    if pooling_dir.is_absolute() or ".." in pooling_dir.parts:
        raise ValueError("gte requires a relative Pooling module path")
    pooling = json.loads((model_dir / pooling_dir / "config.json").read_text())
    if not pooling.get("pooling_mode_cls_token") or any(
        value for key, value in pooling.items() if key.startswith("pooling_mode_") and key != "pooling_mode_cls_token"
    ):
        raise NotImplementedError("gte supports only published CLS pooling")
    return types[-1] == "Normalize"
