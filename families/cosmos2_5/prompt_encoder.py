# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos Reason prompt encoder with a per-layer diffusion-conditioning output."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .denoiser import _Graph
from .denoiser_weights import validate_tensors


MAX_TOKENS = 512
VOCABULARY = 152064
LAYERS = 28
WIDTH = 3584
HEADS = 28
KV_HEADS = 4
HEAD_DIM = 128
INTERMEDIATE = 18944


def prompt_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {"model.embed_tokens.weight": (VOCABULARY, WIDTH), "model.norm.weight": (WIDTH,)}
    for i in range(LAYERS):
        prefix = f"model.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[f"{prefix}.{norm}.weight"] = (WIDTH,)
        for projection, count in (("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS)):
            shapes[f"{prefix}.self_attn.{projection}_proj.weight"] = (count * HEAD_DIM, WIDTH)
            shapes[f"{prefix}.self_attn.{projection}_proj.bias"] = (count * HEAD_DIM,)
        shapes[f"{prefix}.self_attn.o_proj.weight"] = (WIDTH, WIDTH)
        for projection in ("gate", "up"):
            shapes[f"{prefix}.mlp.{projection}_proj.weight"] = (INTERMEDIATE, WIDTH)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (WIDTH, INTERMEDIATE)
    return shapes


def prompt_rotary_tables(length: int = MAX_TOKENS) -> tuple[np.ndarray, np.ndarray]:
    """Text tokens have equal position IDs in all three multimodal axes."""
    half = HEAD_DIM // 2
    inverse = np.power(1_000_000.0, -np.arange(half, dtype=np.float64) / half).astype(np.float32)
    angle = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angle = np.concatenate([angle, angle], axis=1)[None, None]
    return np.cos(angle), np.sin(angle)


def shard_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(f"Invalid prompt encoder shard: {name!r}")
    return root / name


class _ShardedWeights:
    def __init__(self, stack: ExitStack, root: Path, expected):
        from safetensors import safe_open

        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
            raise ValueError("Cosmos Reason checkpoint index requires a weight_map object")
        self.handles = {}
        shards = {}
        metadata = {}
        for key in expected:
            name = index["weight_map"].get(key)
            if name is None:
                raise ValueError(f"Missing tensor {key} in Cosmos Reason checkpoint index")
            path = shard_path(root, name)
            if path not in shards:
                handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                shards[path] = handle, frozenset(handle.keys())
            handle, keys = shards[path]
            if key not in keys:
                raise ValueError(f"Missing tensor {key} in indexed shard {path.name}")
            header = handle.get_slice(key)
            metadata[key] = (tuple(header.get_shape()), header.get_dtype())
            self.handles[key] = handle
        validate_tensors(expected, metadata)

    def get_tensor(self, key):
        return self.handles[key].get_tensor(key)


def _attention(graph, rows, weights, prefix, rotary):
    network = graph.network
    trt = graph.trt
    query, key, value = (
        graph.shape(
            graph.linear(rows, weights, f"{prefix}.{name}_proj", bias=True),
            (1, MAX_TOKENS, heads, HEAD_DIM),
            (0, 2, 1, 3),
        )
        for name, heads in (("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS))
    )
    query = graph.apply_rope(query, rotary, round_products=True)
    key = graph.apply_rope(key, rotary, round_products=True)
    # Preserve the scale in FP32 so the query is not rounded before the dot product.
    query = graph.binary("PROD", graph.fp32(query), graph.scalar(HEAD_DIM**-0.5, 4))
    layer = network.add_attention(
        query, graph.fp32(key), graph.fp32(value), trt.AttentionNormalizationOp.SOFTMAX, True
    )
    if layer is None:
        raise RuntimeError(f"Unable to create Cosmos Reason attention for {prefix}")
    layer.decomposable = True
    result = graph.shape(layer.get_output(0), (1, HEADS, MAX_TOKENS, HEAD_DIM), (0, 2, 1, 3))
    return graph.linear(graph.shape(result, (MAX_TOKENS, WIDTH)), weights, f"{prefix}.o_proj")


def _layer(graph, value, weights, index, rotary):
    prefix = f"model.layers.{index}"
    norm = graph.normalize(
        value,
        weight=graph.weight(weights, f"{prefix}.input_layernorm.weight"),
        round_before_weight=True,
    )
    value = graph.add(value, _attention(graph, norm, weights, f"{prefix}.self_attn", rotary))
    norm = graph.normalize(
        value,
        weight=graph.weight(weights, f"{prefix}.post_attention_layernorm.weight"),
        round_before_weight=True,
    )
    gate = graph.silu(graph.linear(norm, weights, f"{prefix}.mlp.gate_proj"))
    up = graph.linear(norm, weights, f"{prefix}.mlp.up_proj")
    projected = graph.binary("PROD", graph.fp32(gate), graph.fp32(up))
    return graph.add(value, graph.linear(projected, weights, f"{prefix}.mlp.down_proj"))


def _standardize(graph, value):
    value = graph.fp32(value)
    magnitude = graph.reduce_last("MAX", graph.unary("ABS", value))
    scale = graph.binary("MAX", magnitude, graph.scalar(1.0, 2))
    value = graph.binary("DIV", value, scale)
    value = graph.binary("SUB", value, graph.reduce_last("AVG", value))
    variance = graph.reduce_last("AVG", graph.binary("PROD", value, value))
    variance = graph.binary("PROD", variance, graph.scalar(WIDTH / (WIDTH - 1), 2))
    spread = graph.unary("SQRT", variance)
    epsilon = graph.binary("DIV", graph.scalar(1e-8, 2), scale)
    denominator = graph.binary("SUM", spread, epsilon)
    denominator = graph.binary("MAX", denominator, graph.scalar(np.finfo(np.float32).tiny, 2))
    return graph.compute(graph.binary("DIV", value, denominator))


def _conditioning_states(graph, rows, weights, rotary):
    embeddings = []
    for index in range(LAYERS):
        rows = _layer(graph, rows, weights, index, rotary)
        emitted = rows
        if index + 1 == LAYERS:
            emitted = graph.normalize(
                rows, weight=graph.weight(weights, "model.norm.weight"), round_before_weight=True
            )
        embeddings.append(_standardize(graph, emitted))
    return embeddings


def build_prompt_encoder(model_dir: Path, *, verbose: bool, fp32_compute: bool = False) -> bytes:
    """Compile a text-only prefill that returns 28 standardized hidden states."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(trt, network, fp32_compute=fp32_compute)
    input_ids = network.add_input("input_ids", trt.int32, (MAX_TOKENS,))
    rotary = tuple(graph.constant(table) for table in prompt_rotary_tables())
    with ExitStack() as stack:
        weights = _ShardedWeights(stack, model_dir, prompt_shapes())
        embedding = graph.constant(graph.weight(weights, "model.embed_tokens.weight"), bf16=True)
        rows = network.add_gather(embedding, input_ids, axis=0).get_output(0)
        output = graph.concat(_conditioning_states(graph, rows, weights, rotary), axis=1)
        output.name = "prompt_hidden_states"
        network.mark_output(output)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT failed to build the Cosmos Reason prompt encoder")
        return bytes(plan)
