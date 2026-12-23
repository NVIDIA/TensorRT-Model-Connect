# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native incremental Mellum decoder with routed experts and fixed KV storage."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tensorrt as trt

from .plan_stream import PlanWriter


def _shard_path(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Mellum shard names must be relative snapshot paths")
    relative = Path(name)
    if relative.is_absolute() or any(part in (".", "..") for part in name.split("/")):
        raise ValueError("Mellum shard names must stay inside the snapshot")
    root = directory.resolve(strict=True)
    candidate = root / relative
    resolved = candidate.resolve(strict=True)
    if resolved.is_relative_to(root) and resolved.is_file():
        return candidate
    # Hub snapshots intentionally link into the same repository's cache blobs.
    repository = root.parent.parent
    blobs = repository / "blobs"
    if (
        root.parent.name == "snapshots"
        and repository.name.startswith("models--")
        and not blobs.is_symlink()
        and blobs.is_dir()
        and resolved.is_relative_to(blobs.resolve(strict=True))
        and resolved.is_file()
    ):
        return candidate
    raise ValueError("Mellum shard resolves outside its snapshot and repository cache")


# Projection weights stored as bf16 in a bf16 build. The router and the norms stay fp32.
_BF16_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)
PRECISIONS = ("bf16", "fp32")


def _is_bf16_weight(key):
    return key in ("model.embed_tokens.weight", "lm_head.weight") or key.endswith(_BF16_SUFFIXES)


def load_weights(directory, cfg, precision="fp32"):
    """Checkpoint tensors in the graph layout.

    In a bf16 build the attention projections, the embedding, ``lm_head`` and the expert
    stacks are ``np.uint16`` arrays holding the bf16 bits of the checkpoint; the rest is fp32.
    """
    import torch
    from safetensors import safe_open

    if precision not in PRECISIONS:
        raise ValueError(f"Mellum precision must be one of {PRECISIONS}, not {precision!r}")
    bf16 = precision == "bf16"
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    # Pack original expert tensors directly into their graph layout. Avoid a
    # second complete copy of the experts while retaining every original tensor.
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(
                safe_open(str(_shard_path(directory, name)), framework="pt", device="cpu")
            )
            for name in set(index.values())
        }

        def read(key, sixteen=False):
            tensor = files[index[key]].get_tensor(key)
            if sixteen:
                return tensor.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            return tensor.float().numpy()

        weights = {
            key: read(key, bf16 and _is_bf16_weight(key))
            for key in index
            if ".mlp.experts." not in key
        }
        experts, middle, width = (
            cfg["num_experts"],
            cfg["moe_intermediate_size"],
            cfg["hidden_size"],
        )
        dtype = np.uint16 if bf16 else np.float32
        for layer in range(cfg["num_hidden_layers"]):
            prefix = f"model.layers.{layer}.mlp.experts"
            up = np.empty((experts, 2 * middle, width), dtype=dtype)
            down = np.empty((experts, width, middle), dtype=dtype)
            for expert in range(experts):
                up[expert, :middle] = read(f"{prefix}.{expert}.gate_proj.weight", bf16)
                up[expert, middle:] = read(f"{prefix}.{expert}.up_proj.weight", bf16)
                down[expert] = read(f"{prefix}.{expert}.down_proj.weight", bf16)
            weights[prefix + ".gate_up"] = up
            weights[prefix + ".down"] = down
    return weights


def _rope_tables(cfg, length, width):
    import torch
    from transformers import MellumConfig
    from transformers.models.mellum.modeling_mellum import MellumRotaryEmbedding

    with torch.device("cpu"), torch.no_grad():
        rotary = MellumRotaryEmbedding(MellumConfig(**cfg), device="cpu").to(dtype=torch.float32)
        operand = torch.empty(1, length, width, device="cpu", dtype=torch.float32)
        positions = torch.arange(length, device="cpu", dtype=torch.int64)[None, :]
        return {
            kind: tuple(x.numpy()[0] for x in rotary(operand, positions, kind))
            for kind in set(cfg["layer_types"])
        }


def build_engine(weights, cfg, length, stream, verbose=False, quant=None, *, precision="fp32"):
    """Build the one-token decode engine and write the plan to ``stream``.

    ``precision`` ``bf16`` runs the attention projections, the experts and ``lm_head`` as bf16
    GEMMs (``weights`` from ``load_weights(..., "bf16")``); the residual stream, the norms, the
    router, the attention scores and the KV cache stay fp32 in both precisions. ``quant`` is the
    FP8 expert context of a quantized build (bf16 precision only).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Mellum precision must be one of {PRECISIONS}, not {precision!r}")
    if quant is not None and precision != "bf16":
        raise ValueError("Mellum FP8 quantization requires precision bf16")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keeps per-layer tactic names in the plan so the FP8 GEMMs can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width, heads, kv, dim = (
        cfg[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim")
    )
    top = cfg["num_experts_per_tok"]
    middle = cfg["moe_intermediate_size"]

    # TensorRT reads constant weights when the engine is built; keep them alive until then.
    keep_alive = []

    def const(value):
        if isinstance(value, np.ndarray) and value.dtype == np.uint16:
            value = np.ascontiguousarray(value)
            keep_alive.append(value)
            data = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
            return net.add_constant(value.shape, data).get_output(0)
        value = np.ascontiguousarray(value, dtype=np.float32)
        keep_alive.append(value)
        return net.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def op(a, b, kind):
        return net.add_elementwise(a, b, kind).get_output(0)

    def add(a, b):
        return op(a, b, trt.ElementWiseOperation.SUM)

    def mul(a, b):
        return op(a, b, trt.ElementWiseOperation.PROD)

    def reshape(x, shape):
        layer = net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def cast(x, dtype):
        return x if x.dtype == dtype else net.add_cast(x, dtype).get_output(0)

    def matmul(x, w):
        """``x @ w^T`` in the type of ``w`` (fp32 or bf16), returned as fp32."""
        product = net.add_matrix_multiply(
            cast(x, w.dtype), trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return cast(product, trt.float32)

    def linear(x, key):
        return matmul(x, const(weights[key + ".weight"]))

    def norm(x, key):
        axis = len(x.shape) - 1
        average = net.add_reduce(mul(x, x), trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
        ones = (1,) * len(x.shape)
        root = net.add_unary(
            add(average, const(np.full(ones, cfg["rms_norm_eps"]))), trt.UnaryOperation.SQRT
        ).get_output(0)
        gamma_shape = (1,) * axis + (int(x.shape[-1]),)
        return mul(
            op(x, root, trt.ElementWiseOperation.DIV),
            const(weights[key + ".weight"].reshape(gamma_shape)),
        )

    def silu(x):
        return mul(x, net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def expert_stack(prefix, name, fp8, expert_ids):
        """The selected experts ``[top, out, in]`` of one projection, in the GEMM type.

        A Gather is faster here than one dynamic slice per expert (bf16, B200 and B300): the
        experts are small and slices add a kernel per expert. An FP8 projection gathers its FP8
        grid values and dequantizes them to bf16.
        """
        if fp8 is None or name not in fp8:
            stack = const(weights[f"{prefix}.mlp.experts.{name}"])
            return net.add_gather(stack, expert_ids, 0).get_output(0)
        experts = fp8[name]
        picked = net.add_gather(quant.weight_grid(net, experts), expert_ids, 0).get_output(0)
        return quant.dequantize_weight(net, picked, experts, trt.bfloat16)

    token = net.add_input("input_ids", trt.int32, (1,))
    position = net.add_input("position", trt.int32, (1,))
    indices = net.add_constant((length,), np.arange(length, dtype=np.int32)).get_output(0)
    current = op(indices, position, trt.ElementWiseOperation.EQUAL)
    write = reshape(current, (1, 1, length, 1))
    future = op(indices, position, trt.ElementWiseOperation.GREATER)
    mask = reshape(
        mul(net.add_cast(future, trt.float32).get_output(0), const(np.array([-1e9]))),
        (1, 1, 1, 1, length),
    )
    hidden = cast(
        net.add_gather(const(weights["model.embed_tokens.weight"]), token, 0).get_output(0),
        trt.float32,
    )
    tables = {
        kind: tuple(
            reshape(net.add_gather(const(x), position, 0).get_output(0), (1, 1, 1, dim))
            for x in pair
        )
        for kind, pair in _rope_tables(cfg, length, width).items()
    }
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        normal = norm(hidden, prefix + ".input_layernorm")
        query = norm(
            reshape(linear(normal, prefix + ".self_attn.q_proj"), (heads, dim)),
            prefix + ".self_attn.q_norm",
        )
        key = norm(
            reshape(linear(normal, prefix + ".self_attn.k_proj"), (kv, dim)),
            prefix + ".self_attn.k_norm",
        )
        query = reshape(query, (1, heads, 1, dim))
        key = reshape(key, (1, kv, 1, dim))
        value = reshape(linear(normal, prefix + ".self_attn.v_proj"), (1, kv, 1, dim))
        cosine, sine = tables[cfg["layer_types"][layer]]

        def rope(x, nheads):
            first = net.add_slice(
                x, (0, 0, 0, 0), (1, nheads, 1, dim // 2), (1, 1, 1, 1)
            ).get_output(0)
            second = net.add_slice(
                x, (0, 0, 0, dim // 2), (1, nheads, 1, dim // 2), (1, 1, 1, 1)
            ).get_output(0)
            second = net.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
            concat = net.add_concatenation([second, first])
            concat.axis = 3
            return add(mul(x, cosine), mul(concat.get_output(0), sine))

        query = rope(query, heads)
        key = rope(key, kv)
        old_k = net.add_input(f"cache_k_{layer}", trt.float32, (1, kv, length, dim))
        old_v = net.add_input(f"cache_v_{layer}", trt.float32, (1, kv, length, dim))
        key = net.add_select(write, key, old_k).get_output(0)
        value = net.add_select(write, value, old_v).get_output(0)
        for tensor, name in ((key, f"present_k_{layer}"), (value, f"present_v_{layer}")):
            tensor.name = name
            net.mark_output(tensor)
        query = reshape(query, (1, kv, heads // kv, 1, dim))
        grouped_key = reshape(key, (1, kv, 1, length, dim))
        grouped_value = reshape(value, (1, kv, 1, length, dim))
        scores = net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, grouped_key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = add(mul(scores, const(np.full((1, 1, 1, 1, 1), dim**-0.5))), mask)
        probability = net.add_softmax(scores)
        probability.axes = 16
        attended = net.add_matrix_multiply(
            probability.get_output(0),
            trt.MatrixOperation.NONE,
            grouped_value,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        hidden = add(
            hidden, linear(reshape(attended, (1, heads * dim)), prefix + ".self_attn.o_proj")
        )
        normal = norm(hidden, prefix + ".post_attention_layernorm")
        router = linear(normal, prefix + ".mlp.gate")
        probability = net.add_softmax(router)
        probability.axes = 2
        selection = net.add_topk(probability.get_output(0), trt.TopKOperation.MAX, top, 2)
        scores = selection.get_output(0)
        total = net.add_reduce(scores, trt.ReduceOperation.SUM, 2, True).get_output(0)
        scores = reshape(op(scores, total, trt.ElementWiseOperation.DIV), (top, 1, 1))
        expert_ids = reshape(selection.get_output(1), (top,))
        inner_input = reshape(normal, (1, 1, width))
        fp8 = None if quant is None else quant.experts[layer]
        up, down = (expert_stack(prefix, name, fp8, expert_ids) for name in ("gate_up", "down"))
        if fp8 is not None:
            inner_input = quant.activation(
                net, inner_input, fp8["gate_up"].input_scale, trt.bfloat16
            )
        projected = matmul(inner_input, up)
        gate = net.add_slice(projected, (0, 0, 0), (top, 1, middle), (1, 1, 1)).get_output(0)
        value = net.add_slice(projected, (0, 0, middle), (top, 1, middle), (1, 1, 1)).get_output(0)
        result = matmul(mul(silu(gate), value), down)
        merged = net.add_reduce(mul(result, scores), trt.ReduceOperation.SUM, 1, False).get_output(
            0
        )
        hidden = add(hidden, merged)
    logits = linear(norm(hidden, "model.norm"), "lm_head")
    logits.name = "logits"
    net.mark_output(logits)
    if not builder.build_serialized_network_to_stream(net, options, PlanWriter(stream)):
        raise RuntimeError("Mellum engine build failed")
    keep_alive.clear()


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Mellum requires text_continuation with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mellum does not support dynamic_kv_cache")
    if (
        request.precision not in PRECISIONS
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "Mellum supports one bf16 or fp32 sequence with a fixed KV profile"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mellum does not support max_prefill_tokens")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError(f"Mellum supports quantization none or fp8, not {quantization!r}")
    if quantization == "fp8" and request.precision != "bf16":
        # The FP8 recipe was measured on the default bf16 build.
        raise ValueError("Mellum quantization=fp8 requires precision bf16 (the default)")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    length = request.max_sequence_length or 128
    if (
        cfg["model_type"] != "mellum"
        or cfg["attention_bias"]
        or cfg["hidden_act"] != "silu"
        or not cfg["norm_topk_prob"]
        or set(cfg["mlp_layer_types"]) != {"sparse"}
    ):
        raise ValueError("Expected Mellum normalized top-k sparse decoder")
    if not 2 <= length <= min(1024, cfg["sliding_window"], cfg["max_position_embeddings"]):
        raise ValueError("Mellum fixed KV profile must fit inside the sliding attention window")
    eos = cfg["eos_token_id"]
    if type(eos) is not int or not 0 <= eos < cfg["vocab_size"]:
        raise ValueError("Mellum requires one in-range integer EOS token")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    writer.set_header(family="mellum", task=request.task, backend=request.backend)
    with writer.open_section("model.plan") as section:
        weights = load_weights(directory, cfg, request.precision)
        quant = None
        if quantization == "fp8":
            from .quantization import calibrate_mellum_fp8

            quant = calibrate_mellum_fp8(cfg, weights)
        build_engine(
            weights, cfg, length, section, request.verbose, quant, precision=request.precision
        )
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=cfg["hidden_size"],
            layers=cfg["num_hidden_layers"],
            kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            vocab_size=cfg["vocab_size"],
            eos_id=cfg["eos_token_id"],
        ),
    )
