# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BioGPT learned positions, pre-normalized decoder, and Moses word BPE.

The projections, the MLP activation and the language head run in the build precision (fp16
by default, bf16 or FP32). The embeddings are added, and the residual stream, the layer
norms, the attention scores and softmax and the key/value cache stay FP32 in every
precision; the engine inputs and outputs (cache and logits) are FP32. ``--quantization fp8``
routes the attention output and MLP output projections through FP8 Q/DQ (see
quantization.py).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from .quantization import make_quant_context

PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


class Graph:
    def __init__(self, network, config, weights, capacity, dtype=trt.float32, quant_ctx=None):
        self.n, self.c, self.w, self.capacity, self.dtype = (
            network,
            config,
            weights,
            capacity,
            dtype,
        )
        self.quant = quant_ctx
        self.constants = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def weight(self, value):
        """A constant in the compute type (bf16 through a cast TensorRT folds at build)."""
        if self.dtype == trt.float16:
            return self.constant(value, np.float16)
        return self.cast(self.constant(value), self.dtype)

    def binary(self, x, y, op=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, op).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(self, x, name):
        """``x @ weight.T + bias`` in the compute type."""
        if self.quant is not None and self.quant.should_quantize(name):
            x = self.quant.matmul(self.n, self.cast(x, self.dtype), name, self.w[name + ".weight"])
        else:
            x = self.n.add_matrix_multiply(
                self.cast(x, self.dtype),
                trt.MatrixOperation.NONE,
                self.weight(self.w[name + ".weight"]),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.weight(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name):
        mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, 2, True).get_output(0)
        x = self.binary(x, mean, trt.ElementWiseOperation.SUB)
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 2, True).get_output(0)
        # Upstream BioGPT constructs nn.LayerNorm without passing config.layer_norm_eps.
        denominator = self.n.add_unary(
            self.binary(variance, self.constant([[1e-5]])), trt.UnaryOperation.SQRT
        ).get_output(0)
        x = self.binary(x, denominator, trt.ElementWiseOperation.DIV)
        x = self.binary(
            x, self.constant(self.w[name + ".weight"].reshape(1, -1)), trt.ElementWiseOperation.PROD
        )
        return self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1)))

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)

    def build(self):
        c, cap = self.c, self.capacity
        width, heads = c["hidden_size"], c["num_attention_heads"]
        dim = width // heads
        token = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        hidden = self.cast(
            self.n.add_gather(
                self.weight(self.w["biogpt.embed_tokens.weight"]), token, 0
            ).get_output(0),
            trt.float32,
        )
        if c.get("scale_embedding", True):
            hidden = self.binary(
                hidden, self.constant([[math.sqrt(width)]]), trt.ElementWiseOperation.PROD
            )
        pos = self.binary(position, self.constant([2], np.int32))
        hidden = self.binary(
            hidden,
            self.cast(
                self.n.add_gather(
                    self.weight(self.w["biogpt.embed_positions.weight"]), pos, 0
                ).get_output(0),
                trt.float32,
            ),
        )
        indices = self.constant(np.arange(cap), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        mask = self.n.add_select(
            future,
            self.constant(np.full(cap, np.finfo(np.float32).min)),
            self.constant(np.zeros(cap)),
        ).get_output(0)
        mask = self.reshape(mask, (1, 1, cap))
        replace = self.reshape(
            self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (cap, 1)
        )
        for layer in range(c["num_hidden_layers"]):
            prefix = f"biogpt.layers.{layer}"
            normalized = self.norm(hidden, prefix + ".self_attn_layer_norm")
            q, k, v = [
                self.cast(self.linear(normalized, f"{prefix}.self_attn.{n}_proj"), trt.float32)
                for n in ("q", "k", "v")
            ]
            cached = []
            for kind, value in (("k", k), ("v", v)):
                past = self.n.add_input(f"past_{kind}_{layer}", trt.float32, (cap, width))
                present = self.n.add_select(replace, value, past).get_output(0)
                self.output(present, f"present_{kind}_{layer}")
                cached.append(present)
            q = self.reshape(q, (1, heads, dim), (1, 0, 2))
            k = self.reshape(cached[0], (cap, heads, dim), (1, 0, 2))
            v = self.reshape(cached[1], (cap, heads, dim), (1, 0, 2))
            scores = self.n.add_matrix_multiply(
                q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            scores = self.binary(
                scores, self.constant([[[dim**-0.5]]]), trt.ElementWiseOperation.PROD
            )
            softmax = self.n.add_softmax(self.binary(scores, mask))
            softmax.axes = 4
            attended = self.n.add_matrix_multiply(
                softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
            ).get_output(0)
            attended = self.reshape(attended, (1, width))
            attended = self.linear(attended, prefix + ".self_attn.out_proj")
            hidden = self.binary(hidden, self.cast(attended, trt.float32))
            inner = self.linear(self.norm(hidden, prefix + ".final_layer_norm"), prefix + ".fc1")
            inner = self.n.add_activation(inner, trt.ActivationType.GELU_ERF).get_output(0)
            hidden = self.binary(
                hidden, self.cast(self.linear(inner, prefix + ".fc2"), trt.float32)
            )
        logits = self.linear(self.norm(hidden, "biogpt.layer_norm"), "output_projection")
        self.output(self.cast(logits, trt.float32), "logits")


def validate_config(config):
    if config.get("model_type") != "biogpt" or config.get("hidden_act", "gelu") != "gelu":
        raise ValueError("biogpt requires the BioGPT GELU decoder")
    for name in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
    ):
        if not isinstance(config.get(name), int) or config[name] <= 0:
            raise ValueError(f"biogpt invalid {name}")
    if config["hidden_size"] % config["num_attention_heads"]:
        raise ValueError("biogpt hidden size must divide into attention heads")
    return config


def required_shapes(config):
    width, inner = config["hidden_size"], config["intermediate_size"]
    shapes = {
        "biogpt.embed_tokens.weight": (config["vocab_size"], width),
        "biogpt.embed_positions.weight": (config["max_position_embeddings"] + 2, width),
        "biogpt.layer_norm.weight": (width,),
        "biogpt.layer_norm.bias": (width,),
        "output_projection.weight": (config["vocab_size"], width),
    }
    for index in range(config["num_hidden_layers"]):
        p = f"biogpt.layers.{index}."
        for name in ("self_attn_layer_norm", "final_layer_norm"):
            shapes[p + name + ".weight"] = shapes[p + name + ".bias"] = (width,)
        for name, rows, cols in [
            ("self_attn." + n + "_proj", width, width) for n in ("q", "k", "v", "out")
        ] + [("fc1", inner, width), ("fc2", width, inner)]:
            shapes[p + name + ".weight"], shapes[p + name + ".bias"] = (rows, cols), (rows,)
    return shapes


def load_weights(root, config):
    import torch

    path = root / "pytorch_model.bin"
    with path.open("rb") as file:
        is_zip = file.read(2) == b"PK"
    source = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zip)
    weights = {}
    for name, shape in required_shapes(config).items():
        if name not in source or tuple(source[name].shape) != shape:
            raise ValueError(f"biogpt missing or invalid tensor: {name}, expected {shape}")
        weights[name] = source[name].float().numpy()
    return weights


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, config, weights, capacity, PRECISIONS[precision], quant_ctx)
    graph.build()
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("biogpt TensorRT build failed")
    return bytes(plan)


def tokenizer_spec(root):
    from sacremoses import MosesTokenizer, MosesDetokenizer
    from sacremoses.util import CJKChars
    from transformers import BioGptTokenizer

    tokenizer = BioGptTokenizer.from_pretrained(root, trust_remote_code=False)
    moses, detokenizer = MosesTokenizer(lang="en"), MosesDetokenizer(lang="en")
    names = [
        "DEDUPLICATE_SPACE",
        "ASCII_JUNK",
        "PAD_NOT_ISALNUM",
        "AGGRESSIVE_HYPHEN_SPLIT",
        "COMMA_SEPARATE_1",
        "COMMA_SEPARATE_2",
        "COMMA_SEPARATE_3",
        "TRAILING_DOT_APOSTROPHE",
    ]

    def rule(pair):
        return [pair[0].pattern, pair[1]]

    return {
        "schema_version": 1,
        "vocab": tokenizer.encoder,
        "merges": [[*pair, rank] for pair, rank in tokenizer.bpe_ranks.items()],
        "rules": {name: rule(getattr(moses, name)) for name in names},
        "apostrophes": [rule(pair) for pair in moses.ENGLISH_SPECIFIC_APOSTROPHE],
        "escape": [rule(pair) for pair in moses.MOSES_ESCAPE_XML_REGEXES],
        "unescape": [rule(pair) for pair in detokenizer.MOSES_UNESCAPE_XML_REGEXES],
        "alpha": moses.IsAlpha,
        "lower": moses.IsLower,
        "prefixes": moses.NONBREAKING_PREFIXES,
        "numeric_prefixes": moses.NUMERIC_ONLY_PREFIXES,
        "cjk_ranges": CJKChars.ranges,
        "currency": detokenizer.IsSc,
        "detokenizer_alpha": detokenizer.IsAlpha,
    }


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("biogpt does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("biogpt does not support max_prefill_tokens")
    if (
        request.task != "text_generation"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError(
            "biogpt requires text_generation, precision fp16, bf16 or fp32, backend=trt"
        )
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"biogpt does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"biogpt supports quantization fp8 or none; got {request.quantization!r}"
        )
    quantized = request.quantization == "fp8"
    if quantized and request.precision == "fp32":
        raise NotImplementedError("biogpt fp8 builds need precision fp16 or bf16")
    root = Path(request.model_dir)
    config = validate_config(json.loads((root / "config.json").read_text()))
    # Leave room for both prompt tokens and the public 128-token generation default.
    capacity = request.max_sequence_length if request.max_sequence_length is not None else 256
    if not 2 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("biogpt cache capacity requires 2 to max_position_embeddings positions")
    weights = load_weights(root, config)
    # The projections are quantized from the original checkpoint while the graph is built,
    # with the stored activation scales. Quantized weights are never stored.
    quant_ctx = make_quant_context(weights, config) if quantized else None
    plan = compile_engine(config, weights, capacity, request.verbose, request.precision, quant_ctx)
    writer.set_header(family="biogpt", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", plan)
    writer.add_json("tokenizer.json", tokenizer_spec(root))
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "vocab_size": config["vocab_size"],
            "num_layers": config["num_hidden_layers"],
            "kv_width": config["hidden_size"],
            "max_sequence_length": capacity,
            "bos_token_id": config.get("bos_token_id", 0),
            "eos_token_id": config.get("eos_token_id", 2),
        },
    )
