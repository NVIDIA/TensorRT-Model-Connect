# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a complete BF16 Flint bundle with family-owned layer engines."""

from dataclasses import asdict
from pathlib import Path
import shutil
import tensorrt as trt

from .config import Config
from .graph import EXPERT_INPUTS, head_network, layer_network
from .weights import Weights
from .cli import coerce_request

# Prompt rows per prefill engine call. A prefill call never has one row: a
# batched expert GEMM of one row with input expert stacks is wrong on
# TensorRT 11.1, and one-row prompts use the decode engine.
PREFILL_ROWS = 256
PREFILL_OPT_ROWS = 128


def engine(weights, config, layer, max_sequence_length, verbose=False, prefill_rows=0):
    """Serialize one layer engine (decode when ``prefill_rows`` is 0) or the head."""
    prefill = prefill_rows > 0
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = (
        head_network(network, weights, config)
        if layer is None
        else layer_network(network, weights, config, layer, prefill)
    )
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024**3)
    options.clear_flag(trt.BuilderFlag.TF32)
    if layer is not None:
        profile = builder.create_optimization_profile()
        limit = (
            min(max_sequence_length, config.sliding_window)
            if config.layer_types[layer] == "sliding_attention"
            else max_sequence_length
        )
        rows = (2, min(PREFILL_OPT_ROWS, prefill_rows), prefill_rows) if prefill else (1, 1, 1)
        past = (1, min(32, limit), limit)
        for name in ("past_k", "past_v"):
            profile.set_shape(
                name, *((config.num_key_value_heads, n, config.head_dim) for n in past)
            )
        profile.set_shape("mask", *((1, r, n + r) for r, n in zip(rows, past)))
        if prefill:
            profile.set_shape("hidden", *((r, config.hidden_size) for r in rows))
            profile.set_shape("position", *((r,) for r in rows))
        options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    # graph owns NumPy arrays referenced by TensorRT constants until serialization.
    assert graph is not None
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build Flint layer {layer}")
    return bytes(plan)


def expert_names(config, layer):
    """Checkpoint tensors of one layer's expert section, in engine-input order."""
    if layer in config.mlp_only_layers:
        return []
    prefix = f"model.layers.{layer}.mlp.experts"
    return [
        f"{prefix}.{expert}.{projection}.weight"
        for _, projection in EXPERT_INPUTS
        for expert in range(config.num_experts)
    ]


def build(request, writer):
    request = coerce_request(request)
    directory = Path(request.model_dir)
    config = Config.load(directory)
    limit = request.max_sequence_length or 1024
    if not 1 <= limit <= config.max_position_embeddings:
        raise ValueError("Flint context exceeds checkpoint capacity")
    weights = Weights(directory)
    # 0 when the context is too short for a prefill call of two rows.
    prefill_rows = min(PREFILL_ROWS, limit) if limit >= 2 else 0
    writer.set_header(family="flint", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            **asdict(config),
            "max_sequence_length": limit,
            "precision": "bf16",
            "prefill_max_length": prefill_rows,
        },
    )
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        with writer.open_section(filename) as stream, (directory / filename).open("rb") as source:
            shutil.copyfileobj(source, stream)
    with writer.open_section("embedding.bf16") as stream:
        _, _, _, entry = weights.describe("model.embed_tokens.weight")
        if entry["dtype"] != "BF16" or entry["shape"] != [config.vocab_size, config.hidden_size]:
            raise ValueError("Flint embedding must be BF16 [vocabulary, hidden]")
        weights.copy("model.embed_tokens.weight", stream)
    # Sections: decode/<layer>.plan (one row), prefill/<layer>.plan (2 to
    # prefill_max_length rows) and experts/<layer>.bin (the gate, up and down
    # expert stacks back to back, bound by both engines). The decode plans are
    # not named layers/<layer>.plan, so a runtime without expert binding
    # rejects this bundle instead of running unbound expert inputs.
    for layer in range(config.num_hidden_layers):
        print(f"Building Flint layer {layer + 1}/{config.num_hidden_layers}", flush=True)
        if names := expert_names(config, layer):
            with writer.open_section(f"experts/{layer}.bin") as stream:
                for name in names:
                    _, _, _, entry = weights.describe(name)
                    if entry["dtype"] != "BF16":
                        raise ValueError("Flint routed experts must be BF16")
                    weights.copy(name, stream)
        writer.add_bytes(
            f"decode/{layer}.plan", engine(weights, config, layer, limit, request.verbose)
        )
        if prefill_rows:
            writer.add_bytes(
                f"prefill/{layer}.plan",
                engine(weights, config, layer, limit, request.verbose, prefill_rows),
            )
    writer.add_bytes("head.plan", engine(weights, config, None, limit, request.verbose))
    weights.finish()
