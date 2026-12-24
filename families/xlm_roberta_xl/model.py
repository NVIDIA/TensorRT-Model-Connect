# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-normalized XLM-RoBERTa-XL encoder with learned absolute positions.

The encoder runs in fp16 (default) or fp32. Engine inputs and the ``hidden_states`` output stay
float32 at both precisions; layer norms take their statistics in float32 and the padding mask is
built in float32 before it is cast to the work type.
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

# Work type and numpy storage type of the constants per build precision.
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def geometry(config):
    if config.get("model_type") != "xlm-roberta-xl":
        raise ValueError("xlm_roberta_xl requires model_type=xlm-roberta-xl")
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size",
                "max_position_embeddings", "vocab_size", "type_vocab_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"xlm_roberta_xl requires positive integer {key}")
    if config["hidden_size"] % config["num_attention_heads"]:
        raise ValueError("xlm_roberta_xl hidden width must be divisible by the head count")
    if config.get("hidden_act", "gelu") != "gelu" or config.get("position_embedding_type", "absolute") != "absolute":
        raise NotImplementedError("xlm_roberta_xl requires exact GELU and absolute positions")
    if config.get("is_decoder", False) or config.get("add_cross_attention", False):
        raise NotImplementedError("xlm_roberta_xl supports bidirectional encoding")
    return config["num_attention_heads"], config["hidden_size"] // config["num_attention_heads"]


def load_weights(root, config):
    geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {key: source.get_tensor(key).astype(np.float32) for key in source.keys()
                   if key.startswith("roberta.")}
    width, inner = config["hidden_size"], config["intermediate_size"]
    required = {"embeddings.word_embeddings.weight": (config["vocab_size"], width),
                "embeddings.position_embeddings.weight": (config["max_position_embeddings"], width),
                "embeddings.token_type_embeddings.weight": (config["type_vocab_size"], width),
                "encoder.LayerNorm.weight": (width,), "encoder.LayerNorm.bias": (width,)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}."
        for norm in ("attention.self_attn_layer_norm", "LayerNorm"):
            required[prefix + norm + ".weight"] = (width,)
            required[prefix + norm + ".bias"] = (width,)
        for projection in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            required[prefix + projection + ".weight"] = (width, width)
            required[prefix + projection + ".bias"] = (width,)
        for name, shape in (("intermediate.dense.weight", (inner, width)), ("intermediate.dense.bias", (inner,)),
                            ("output.dense.weight", (width, inner)), ("output.dense.bias", (width,))):
            required[prefix + name] = shape
    for name, shape in required.items():
        key = "roberta." + name
        if key not in weights or weights[key].shape != shape:
            raise ValueError(f"xlm_roberta_xl missing or invalid checkpoint tensor: {key}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp16", quant=None):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.heads, self.dim = geometry(config)
        self.work, self.work_numpy = PRECISIONS[precision]
        self.quant = quant
        self.constants = []

    def constant(self, value, dtype=np.float32):
        """A constant of numpy type ``dtype``; the buffer lives as long as the graph."""
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def work_constant(self, value):
        return self.constant(value, self.work_numpy)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(self, x, name):
        fp8_matmul = self.quant.matmul(name) if self.quant is not None else None
        if fp8_matmul is not None:
            x = fp8_matmul(self.n, x)
        else:
            x = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                self.work_constant(self.w[name + ".weight"].T), trt.MatrixOperation.NONE).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.work_constant(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name, dtype=None):
        """Layer norm with float32 statistics; the output has type ``dtype`` (default: the work type)."""
        layer = self.n.add_normalization(self.cast(x, trt.float32),
            self.constant(self.w[name + ".weight"].reshape(1, -1)),
            self.constant(self.w[name + ".bias"].reshape(1, -1)), 1 << 1)
        layer.epsilon = self.c["layer_norm_eps"]
        return self.cast(layer.get_output(0), self.work if dtype is None else dtype)

    def build(self):
        length, width = self.capacity, self.c["hidden_size"]
        ids = self.n.add_input("input_ids", trt.int32, (length,))
        positions = self.n.add_input("position_ids", trt.int32, (length,))
        mask = self.n.add_input("attention_mask", trt.float32, (length,))
        x = self.n.add_gather(self.work_constant(self.w["roberta.embeddings.word_embeddings.weight"]), ids, 0).get_output(0)
        # Upstream adds token types before positions and has no embedding LayerNorm.
        x = self.binary(x, self.work_constant(self.w["roberta.embeddings.token_type_embeddings.weight"][:1]))
        position = self.n.add_gather(self.work_constant(self.w["roberta.embeddings.position_embeddings.weight"]), positions, 0).get_output(0)
        x = self.binary(x, position)
        mask = self.binary(self.constant(np.ones(length)), mask, trt.ElementWiseOperation.SUB)
        mask = self.reshape(self.binary(mask, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, length))
        # In fp16 the -1e9 of a padded key becomes -inf; every row keeps its unpadded keys.
        mask = self.cast(mask, self.work)
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"roberta.encoder.layer.{layer}"
            normalized = self.norm(x, prefix + ".attention.self_attn_layer_norm")
            query, key, value = [self.reshape(self.linear(normalized, prefix + ".attention.self." + name),
                                (length, self.heads, self.dim), (1, 0, 2)) for name in ("query", "key", "value")]
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.work_constant([[[self.dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                                 trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (1, 0, 2)
            merged.reshape_dims = (length, width)
            x = self.binary(self.linear(merged.get_output(0), prefix + ".attention.output.dense"), x)
            intermediate = self.linear(self.norm(x, prefix + ".LayerNorm"), prefix + ".intermediate.dense")
            intermediate = self.n.add_activation(intermediate, trt.ActivationType.GELU_ERF).get_output(0)
            x = self.binary(self.linear(intermediate, prefix + ".output.dense"), x)
        x = self.norm(x, "roberta.encoder.LayerNorm", trt.float32)
        x.name = "hidden_states"
        self.n.mark_output(x)


def compile_engine(config, weights, capacity, verbose=False, precision="fp16", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan inspector show that the projections run as FP8 GEMMs.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, capacity, precision, quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("xlm_roberta_xl TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("xlm_roberta_xl does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("xlm_roberta_xl does not support max_prefill_tokens")
    if request.task != "encoding" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("xlm_roberta_xl requires encoding, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"xlm_roberta_xl does not support {field}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError(f"xlm_roberta_xl supports quantization none or fp8, got {quantization!r}")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    pad_id = config["pad_token_id"]
    if type(pad_id) is not int or not 0 <= pad_id < config["vocab_size"]:
        raise ValueError("xlm_roberta_xl padding token must belong to the checkpoint vocabulary")
    capacity = 256 if request.max_sequence_length is None else request.max_sequence_length
    if capacity < 2:
        raise ValueError("xlm_roberta_xl sequence capacity must fit BOS and EOS")
    if capacity > config["max_position_embeddings"] - pad_id - 1:
        raise ValueError("xlm_roberta_xl sequence capacity exceeds checkpoint positions")
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    model = tokenizer.get("model", {})
    if model.get("type", "Unigram") != "Unigram" or not isinstance(model.get("vocab"), list):
        raise ValueError("xlm_roberta_xl requires its upstream Unigram tokenizer")
    if len(model["vocab"]) > config["vocab_size"]:
        raise ValueError("xlm_roberta_xl base tokenizer exceeds the checkpoint vocabulary")
    model["type"] = "Unigram"
    pre = tokenizer.get("pre_tokenizer") or {}
    norm = tokenizer.get("normalizer") or {}
    steps = norm.get("normalizers", [])
    if (
        pre.get("type") != "Metaspace" or pre.get("replacement") != "▁"
        or pre.get("add_prefix_space", True) is not True
        or pre.get("prepend_scheme", "always") != "always"
        or pre.get("split", True) is not True
        or norm.get("type") != "Sequence" or len(steps) != 2
        or steps[0].get("type") != "Precompiled"
        or not isinstance(steps[0].get("precompiled_charsmap"), str)
        or steps[1] != {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
    ):
        raise ValueError("xlm_roberta_xl requires its upstream normalizer and Metaspace profile")
    for token in tokenizer.get("added_tokens", []):
        if token.get("single_word", False):
            raise ValueError("xlm_roberta_xl does not support single-word added tokens")
        if type(token.get("id")) is not int or not 0 <= token["id"] < config["vocab_size"]:
            raise ValueError("xlm_roberta_xl added token ID is outside the checkpoint vocabulary")
    weights = load_weights(root, config)
    writer.set_header(family="xlm_roberta_xl", task=request.task, backend=request.backend)
    quant = None
    if quantization == "fp8":
        from .quantization import quantize_xlm_roberta_xl

        quant = quantize_xlm_roberta_xl(weights, config, quantization)
    writer.add_bytes("encoder.plan",
                     compile_engine(config, weights, capacity, request.verbose, request.precision, quant))
    writer.add_bytes("tokenizer.json", json.dumps(tokenizer, ensure_ascii=False).encode("utf-8"))
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "hidden_size": config["hidden_size"], "max_sequence_length": capacity, "pad_token_id": config["pad_token_id"]})
