# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPT-J parallel residual blocks and partial adjacent-pair rotary decoding.

The projections, the rotary positions, the MLP activation and the language head run in
the build precision (fp16 by default, bf16 or FP32). The residual stream, the layer norms,
the attention scores and the key/value cache stay FP32 in every precision, as the
Transformers model computes the attention scores in FP32; the engine inputs and outputs
(cache and logits) are FP32. ``--quantization fp8`` routes the
query, key, value and MLP projections through FP8 Q/DQ (see quantization.py).
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import tensorrt as trt

from .quantization import make_quant_context

PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


def geometry(config):
    if config.get("model_type") != "gptj":
        raise ValueError("gptj requires model_type=gptj")
    for key in ("n_embd", "n_head", "n_layer", "n_positions", "vocab_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"gptj requires positive integer {key}")
    hidden, heads = config["n_embd"], config["n_head"]
    if hidden % heads:
        raise ValueError("gptj hidden width must be divisible by the head count")
    dim = hidden // heads
    rotary = config.get("rotary_dim", 64)
    rotary = dim if rotary is None else rotary
    inner = config.get("n_inner") or hidden * 4
    if type(rotary) is not int or rotary <= 0 or rotary > dim or rotary % 2:
        raise ValueError("gptj requires an even rotary width within each head")
    if type(inner) is not int or inner <= 0:
        raise ValueError("gptj requires a positive MLP width")
    if config.get("activation_function", "gelu_new") != "gelu_new":
        raise NotImplementedError("gptj requires gelu_new")
    if config.get("rotary", True) is not True or config.get("tie_word_embeddings", False):
        raise NotImplementedError("gptj requires rotary positions and an untied language head")
    return heads, dim, rotary, inner


def rotary_tables(length, dim):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    powers = np.power(10000.0, exponents).astype(np.float32)
    inverse = np.float32(1) / powers
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    # GPT-J repeats each frequency over an adjacent channel pair.
    return tuple(np.repeat(function(angles).astype(np.float32), 2, axis=-1)
                 for function in (np.cos, np.sin))


def load_weights(root, config):
    import torch

    if torch.__version__ < "2.10.0":
        raise RuntimeError("gptj requires torch >= 2.10.0 before loading the PyTorch checkpoint")
    _, _, _, inner = geometry(config)
    path = root / "pytorch_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    weights = {name: value.float().numpy() for name, value in state.items()
               if not name.endswith((".attn.bias", ".attn.masked_bias"))}
    hidden, vocab = config["n_embd"], config["vocab_size"]
    required = {"transformer.wte.weight": (vocab, hidden), "lm_head.weight": (vocab, hidden),
                "lm_head.bias": (vocab,), "transformer.ln_f.weight": (hidden,),
                "transformer.ln_f.bias": (hidden,)}
    for layer in range(config["n_layer"]):
        prefix = f"transformer.h.{layer}."
        required.update({prefix + "ln_1.weight": (hidden,), prefix + "ln_1.bias": (hidden,)})
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            required[prefix + f"attn.{projection}.weight"] = (hidden, hidden)
        for name, shape in (("fc_in.weight", (inner, hidden)), ("fc_in.bias", (inner,)),
                            ("fc_out.weight", (hidden, inner)), ("fc_out.bias", (hidden,))):
            required[prefix + "mlp." + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"gptj missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, dtype=trt.float32, quant_ctx=None):
        self.n, self.c, self.w, self.capacity, self.dtype = network, config, weights, capacity, dtype
        self.quant = quant_ctx
        self.heads, self.dim, self.rotary, self.inner = geometry(config)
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

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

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
            x = self.n.add_matrix_multiply(self.cast(x, self.dtype), trt.MatrixOperation.NONE,
                self.weight(self.w[name + ".weight"]), trt.MatrixOperation.TRANSPOSE).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.weight(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name):
        layer = self.n.add_normalization(x, self.constant(self.w[name + ".weight"].reshape(1, -1)),
            self.constant(self.w[name + ".bias"].reshape(1, -1)), 1 << 1)
        layer.epsilon = self.c.get("layer_norm_epsilon", 1e-5)
        return layer.get_output(0)

    def rotate(self, x, cos, sin):
        heads, dim, width = self.heads, self.dim, self.rotary
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, width // 2), (1, 1, 2)).get_output(0)
        second = self.n.add_slice(x, (0, 0, 1), (1, heads, width // 2), (1, 1, 2)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = self.n.add_concatenation([self.reshape(negative, (1, heads, width // 2, 1)),
                                         self.reshape(first, (1, heads, width // 2, 1))])
        concat.axis = 3
        rotated = self.reshape(concat.get_output(0), (1, heads, width))
        source = self.n.add_slice(x, (0, 0, 0), (1, heads, width), (1, 1, 1)).get_output(0)
        output = self.binary(self.binary(source, cos, trt.ElementWiseOperation.PROD),
                             self.binary(rotated, sin, trt.ElementWiseOperation.PROD))
        if width != dim:
            tail = self.n.add_slice(x, (0, 0, width), (1, heads, dim - width), (1, 1, 1)).get_output(0)
            concat = self.n.add_concatenation([output, tail])
            concat.axis = 2
            output = concat.get_output(0)
        return self.reshape(output, (1, heads * dim))

    def build(self):
        heads, dim, width = self.heads, self.dim, self.c["n_embd"]
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        x = self.cast(self.n.add_gather(self.weight(self.w["transformer.wte.weight"]), ids, 0).get_output(0),
                      trt.float32)
        cos, sin = [self.cast(self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                           (1, 1, self.rotary)), self.dtype)
                    for table in rotary_tables(self.capacity, self.rotary)]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                            (1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["n_layer"]):
            prefix = f"transformer.h.{layer}"
            normalized = self.norm(x, prefix + ".ln_1")
            query, key = [self.cast(self.rotate(self.linear(normalized, prefix + ".attn." + projection), cos, sin),
                                    trt.float32) for projection in ("q_proj", "k_proj")]
            value = self.cast(self.linear(normalized, prefix + ".attn.v_proj"), trt.float32)
            caches = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, width))
                present = self.n.add_select(insert, current, past).get_output(0)
                present.name = f"present_{component}_{layer}"
                self.n.mark_output(present)
                caches.append(self.reshape(present, (self.capacity, heads, dim), (1, 0, 2)))
            query = self.reshape(query, (heads, 1, dim))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                        caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[dim ** 0.5]]]), trt.ElementWiseOperation.DIV)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE,
                        caches[1], trt.MatrixOperation.NONE).get_output(0)
            context = self.reshape(context, (1, width))
            attention = self.linear(context, prefix + ".attn.out_proj")
            feed_forward = self.linear(normalized, prefix + ".mlp.fc_in")
            feed_forward = self.n.add_activation(feed_forward, trt.ActivationType.GELU_TANH).get_output(0)
            feed_forward = self.linear(feed_forward, prefix + ".mlp.fc_out")
            x = self.binary(self.binary(self.cast(attention, trt.float32), self.cast(feed_forward, trt.float32)), x)
        logits = self.cast(self.linear(self.norm(x, "transformer.ln_f"), "lm_head"), trt.float32)
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, capacity, PRECISIONS[precision], quant_ctx)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("gptj TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("gptj does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("gptj does not support max_prefill_tokens")
    if (request.task not in {"text_continuation", "text_generation"} or request.precision not in PRECISIONS
            or request.backend != "trt"):
        raise ValueError("gptj requires text continuation, precision fp16, bf16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"gptj does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(f"gptj supports quantization fp8 or none; got {request.quantization!r}")
    quantized = request.quantization == "fp8"
    if quantized and request.precision == "fp32":
        raise NotImplementedError("gptj fp8 builds need precision fp16 or bf16")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["n_positions"]:
        raise ValueError("gptj sequence capacity exceeds checkpoint positions")
    for field in ("bos_token_id", "eos_token_id"):
        token_id = config.get(field)
        if type(token_id) is not int or not 0 <= token_id < config["vocab_size"]:
            raise ValueError(f"gptj invalid {field}")
    from tokenizers import Tokenizer

    tokenizer = (root / "tokenizer.json").read_bytes()
    description = json.loads(tokenizer)
    model = description.get("model") or {}
    decoder = description.get("decoder") or {}
    if model.get("type") != "BPE" or decoder.get("type") != "ByteLevel":
        raise ValueError("gptj requires a ByteLevel BPE tokenizer")
    try:
        loaded = Tokenizer.from_str(tokenizer.decode("utf-8"))
    except Exception as exc:
        raise ValueError("gptj invalid tokenizer.json") from exc
    for field in ("bos_token_id", "eos_token_id"):
        if loaded.id_to_token(config[field]) is None:
            raise ValueError(f"gptj tokenizer is missing {field}")
    weights = load_weights(root, config)
    # The projections are quantized from the original checkpoint while the graph is built,
    # with the stored activation scales. Quantized weights are never stored.
    quant_ctx = make_quant_context(weights, config) if quantized else None
    writer.set_header(family="gptj", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose, request.precision, quant_ctx))
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["n_layer"], "kv_width": config["n_embd"], "max_sequence_length": capacity,
        "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"]})
