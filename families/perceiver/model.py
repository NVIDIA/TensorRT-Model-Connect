# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Language Perceiver latents and independent masked-position decoder queries."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Work dtype of the graph per build precision. fp16 keeps LayerNorm statistics in float32
# (graph.add_layer_norm) and the engine I/O unchanged: int32 IDs in, float32 logits out.
_WORK_DTYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


def resolve(root, max_sequence_length=None):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    if cfg.get("model_type") != "perceiver" or cfg.get("architectures") != ["PerceiverForMaskedLM"]:
        raise ValueError("perceiver requires PerceiverForMaskedLM metadata")
    if (
        cfg.get("hidden_act") != "gelu"
        or not cfg.get("use_query_residual", True)
        or cfg.get("vocab_size") != 262
    ):
        raise NotImplementedError(
            "perceiver supports the residual, exact-GELU byte-language checkpoint"
        )
    for key in (
        "d_model",
        "d_latents",
        "num_latents",
        "num_blocks",
        "num_self_attends_per_block",
        "num_cross_attention_heads",
        "num_self_attention_heads",
        "qk_channels",
        "v_channels",
        "cross_attention_widening_factor",
        "self_attention_widening_factor",
        "max_position_embeddings",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"perceiver requires a positive integer {key}")
    if cfg["v_channels"] != cfg["d_latents"] or cfg["d_model"] % 8:
        raise ValueError(
            "perceiver requires latent-width self-attention values and complete decoder heads"
        )
    for heads in (cfg["num_cross_attention_heads"], cfg["num_self_attention_heads"]):
        if cfg["qk_channels"] % heads or cfg["v_channels"] % heads:
            raise ValueError(
                "perceiver query/key and value widths must form complete attention heads"
            )
    tokenizer = json.loads((root / "tokenizer_config.json").read_text())
    special = json.loads((root / "special_tokens_map.json").read_text())
    if tokenizer.get("tokenizer_class") != "PerceiverTokenizer":
        raise ValueError("perceiver requires the checkpoint byte tokenizer metadata")
    for key, expected in (
        ("pad_token", "[PAD]"),
        ("bos_token", "[BOS]"),
        ("eos_token", "[EOS]"),
        ("mask_token", "[MASK]"),
        ("cls_token", "[CLS]"),
        ("sep_token", "[SEP]"),
    ):
        for metadata in (tokenizer, special):
            value = metadata.get(key)
            value = value.get("content") if isinstance(value, dict) else value
            if value != expected:
                raise ValueError(
                    "perceiver special-token metadata disagrees with its byte vocabulary"
                )
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("perceiver sequence profile exceeds its learned positions")
    return dict(
        cfg,
        hidden_size=cfg["d_model"],
        max_sequence_length=maximum,
        mask_index=3,
        vocabulary_id="deepmind/language-perceiver",
    )


def build_engine(weights, cfg, *, precision="fp16", verbose=False):
    if precision not in _WORK_DTYPES:
        raise ValueError(f"perceiver builds fp16 or fp32, got {precision!r}")
    work, work_trt = _WORK_DTYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    maximum = cfg["max_sequence_length"]

    def norm(source, prefix):
        # Perceiver's attention and MLP LayerNorm modules use the PyTorch
        # default epsilon, independent of the legacy config's EPS field.
        return g.add_layer_norm(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], 1e-5
        )

    def linear(source, prefix):
        return g.add_linear(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], dtype=work
        )

    def split_heads(source, heads, channels):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, heads, channels // heads)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    def layer(query, inputs, prefix, heads, query_residual):
        normalized = norm(query, prefix + ".attention.self.layernorm1")
        key_value = (
            normalized if inputs is None else norm(inputs, prefix + ".attention.self.layernorm2")
        )
        attention = prefix + ".attention.self"
        qk_width = weights[attention + ".query.weight"].shape[0]
        value_width = weights[attention + ".value.weight"].shape[0]
        q = split_heads(linear(normalized, attention + ".query"), heads, qk_width)
        k = split_heads(linear(key_value, attention + ".key"), heads, qk_width)
        v = split_heads(linear(key_value, attention + ".value"), heads, value_width)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(
            network, (1, 1, 1, 1), np.asarray((qk_width // heads) ** 0.5), dtype=work
        )
        scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.DIV).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, value_width)
        output = linear(merged.get_output(0), prefix + ".attention.output.dense")
        if query_residual:
            output = g.add_sum(network, output, query)
        inner = linear(norm(output, prefix + ".layernorm"), prefix + ".mlp.dense1")
        inner = linear(g.add_gelu(network, inner, dtype=work), prefix + ".mlp.dense2")
        return g.add_sum(network, inner, output)

    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (1, -1))
    decode_positions = network.add_input("decode_positions", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids", "decode_positions"):
        profile.set_shape(name, (1, 1), (1, min(32, maximum)), (1, maximum))
    settings.add_optimization_profile(profile)
    table = weights["perceiver.input_preprocessor.embeddings.weight"]
    position_table = weights["perceiver.input_preprocessor.position_embeddings.weight"]
    decoder_positions = weights["perceiver.decoder.output_position_encodings.position_embeddings"]
    if (
        table.shape != (262, cfg["d_model"])
        or position_table.shape != (cfg["max_position_embeddings"], cfg["d_model"])
        or decoder_positions.shape != position_table.shape
    ):
        raise ValueError("perceiver input or decoder position tables disagree with metadata")
    inputs = network.add_gather(
        g.add_constant(network, table.shape, table, dtype=work), ids, 0
    ).get_output(0)
    positional = network.add_gather(
        g.add_constant(network, position_table.shape, position_table, dtype=work), positions, 0
    ).get_output(0)
    inputs = g.add_sum(network, inputs, positional)
    latent = weights["perceiver.embeddings.latents"]
    if latent.shape != (cfg["num_latents"], cfg["d_latents"]):
        raise ValueError("perceiver learned latent shape disagrees with metadata")
    hidden = g.add_constant(network, (1, *latent.shape), latent, dtype=work)
    hidden = layer(
        hidden, inputs, "perceiver.encoder.cross_attention", cfg["num_cross_attention_heads"], True
    )
    indices = {
        int(name.split(".")[3])
        for name in weights
        if name.startswith("perceiver.encoder.self_attends.")
    }
    if indices != set(range(cfg["num_self_attends_per_block"])):
        raise ValueError("perceiver latent attention depth disagrees with checkpoint")
    for _ in range(cfg["num_blocks"]):
        for index in range(cfg["num_self_attends_per_block"]):
            hidden = layer(
                hidden,
                None,
                f"perceiver.encoder.self_attends.{index}",
                cfg["num_self_attention_heads"],
                True,
            )
    queries = network.add_gather(
        g.add_constant(network, decoder_positions.shape, decoder_positions, dtype=work),
        decode_positions,
        0,
    ).get_output(0)
    # Decoder rows interact only with latents, so selecting the requested query
    # positions preserves exactly those rows of the full decoder computation.
    decoded = layer(queries, hidden, "perceiver.decoder.decoding_cross_attention", 8, False)
    logits = g.add_linear(network, decoded, table, weights["embedding_decoder.bias"], dtype=work)
    if logits.dtype != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("perceiver engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "masked_text_to_token_scores" or request.backend != "trt":
        raise ValueError("perceiver supports masked_text_to_token_scores on TensorRT")
    if request.precision not in _WORK_DTYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("perceiver supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("perceiver supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("perceiver does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError(
            "perceiver language scores do not support image, video, or generation options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    writer.set_header(family="perceiver", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json(
        "runtime.json",
        {
            k: cfg[k]
            for k in (
                "hidden_size",
                "vocab_size",
                "max_sequence_length",
                "mask_index",
                "vocabulary_id",
            )
        },
    )
