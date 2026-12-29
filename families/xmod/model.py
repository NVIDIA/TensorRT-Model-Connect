# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-normalized X-MOD encoder and its English language adapters."""

import json
from pathlib import Path
import zipfile

import numpy as np
from packaging.version import Version
import tensorrt as trt
import torch


def geometry(config):
    if config.get("model_type") != "xmod":
        raise ValueError("xmod requires model_type=xmod")
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size",
                "max_position_embeddings", "vocab_size", "type_vocab_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"xmod requires positive integer {key}")
    padding = config.get("pad_token_id")
    if type(padding) is not int or not 0 <= padding < config["vocab_size"]:
        raise ValueError("xmod requires a valid pad_token_id")
    epsilon = config.get("layer_norm_eps")
    if type(epsilon) not in (float, int) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("xmod requires a positive finite layer_norm_eps")
    if config["hidden_size"] % config["num_attention_heads"]:
        raise ValueError("xmod hidden width must be divisible by the head count")
    if config.get("hidden_act", "gelu") != "gelu" or config.get("position_embedding_type", "absolute") != "absolute":
        raise NotImplementedError("xmod requires exact GELU and absolute positions")
    if config.get("is_decoder", False) or config.get("add_cross_attention", False):
        raise NotImplementedError("xmod supports bidirectional encoding")
    if config.get("pre_norm", False) or config.get("adapter_layer_norm", False) or not config.get("adapter_reuse_layer_norm", True) or not config.get("ln_before_adapter", True):
        raise NotImplementedError("xmod requires post normalization and reused normalization before adapters")
    if "en_XX" not in config.get("languages", ()):
        raise ValueError("xmod requires the checkpoint English adapter")
    reduction = config.get("adapter_reduction_factor", 2)
    if type(reduction) is not int or reduction <= 0 or config["hidden_size"] % reduction:
        raise ValueError("xmod requires a positive adapter reduction dividing hidden_size")
    return config["num_attention_heads"], config["hidden_size"] // config["num_attention_heads"]


def required_shapes(config):
    geometry(config)
    width, inner = config["hidden_size"], config["intermediate_size"]
    required = {"embeddings.word_embeddings.weight": (config["vocab_size"], width),
                "embeddings.position_embeddings.weight": (config["max_position_embeddings"], width),
                "embeddings.token_type_embeddings.weight": (config["type_vocab_size"], width),
                "embeddings.LayerNorm.weight": (width,), "embeddings.LayerNorm.bias": (width,)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}."
        for norm in ("attention.output.LayerNorm", "output.LayerNorm"):
            required[prefix + norm + ".weight"] = (width,)
            required[prefix + norm + ".bias"] = (width,)
        for projection in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            required[prefix + projection + ".weight"] = (width, width)
            required[prefix + projection + ".bias"] = (width,)
        for name, shape in (("intermediate.dense.weight", (inner, width)), ("intermediate.dense.bias", (inner,)),
                            ("output.dense.weight", (width, inner)), ("output.dense.bias", (width,))):
            required[prefix + name] = shape
        bottleneck = width // config.get("adapter_reduction_factor", 2)
        for name, shape in (("dense1.weight", (bottleneck, width)), ("dense1.bias", (bottleneck,)),
                            ("dense2.weight", (width, bottleneck)), ("dense2.bias", (width,))):
            required[prefix + "output.adapter_modules.en_XX." + name] = shape
    return {"roberta." + key: shape for key, shape in required.items()}


def load_weights(root, config):
    required = required_shapes(config)
    path = root / "pytorch_model.bin"
    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("xmod requires PyTorch 2.10 or later for legacy checkpoint loading")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    weights = {}
    for name, shape in required.items():
        if name not in state or tuple(state[name].shape) != shape:
            raise ValueError(f"xmod missing or invalid checkpoint tensor: {name}, expected {shape}")
        weights[name] = state[name].float().numpy()
    return weights


PRECISIONS = {"fp16": np.float16, "fp32": np.float32}


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp32", quant_ctx=None):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        # FP8 projections (fp16 only); None builds every projection in the work type.
        self.quant = quant_ctx
        self.heads, self.dim = geometry(config)
        # Work type of weights, activations, attention and the residual stream.
        self.dtype = PRECISIONS[precision]
        self.constants = []

    def constant(self, value, dtype=None):
        value = np.ascontiguousarray(value, dtype=self.dtype if dtype is None else dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        target = trt.float16 if dtype == np.float16 else trt.float32
        return x if x.dtype == target else self.n.add_cast(x, target).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def quantized(self, x, modules):
        """Shared Quantize/Dequantize of ``x`` for the FP8 ``modules``, else None."""
        return None if self.quant is None else self.quant.quantize_input(self.n, x, modules)

    def linear(self, x, name, dequantized=None):
        module = name.removeprefix("roberta.encoder.")
        if dequantized is not None and self.quant.should_quantize(module):
            x = self.quant.matmul(self.n, dequantized, module)
        else:
            x = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                self.constant(self.w[name + ".weight"].T), trt.MatrixOperation.NONE).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name):
        # Layer norm statistics stay in float32 for every work type.
        layer = self.n.add_normalization(self.cast(x, np.float32),
            self.constant(self.w[name + ".weight"].reshape(1, -1), np.float32),
            self.constant(self.w[name + ".bias"].reshape(1, -1), np.float32), 1 << 1)
        layer.epsilon = self.c["layer_norm_eps"]
        return self.cast(layer.get_output(0), self.dtype)

    def build(self):
        length, width = self.capacity, self.c["hidden_size"]
        ids = self.n.add_input("input_ids", trt.int32, (length,))
        positions = self.n.add_input("position_ids", trt.int32, (length,))
        mask = self.n.add_input("attention_mask", trt.float32, (length,))
        x = self.n.add_gather(self.constant(self.w["roberta.embeddings.word_embeddings.weight"]), ids, 0).get_output(0)
        # The checkpoint uses token type zero and post-normalized embeddings.
        x = self.binary(x, self.constant(self.w["roberta.embeddings.token_type_embeddings.weight"][:1]))
        position = self.n.add_gather(self.constant(self.w["roberta.embeddings.position_embeddings.weight"]), positions, 0).get_output(0)
        x = self.norm(self.binary(x, position), "roberta.embeddings.LayerNorm")
        mask = self.binary(self.constant(np.ones(length), np.float32), mask, trt.ElementWiseOperation.SUB)
        # -1e4 stays finite in fp16 and still removes padded keys after the softmax.
        penalty = -1e9 if self.dtype == np.float32 else -1e4
        mask = self.binary(mask, self.constant([penalty], np.float32), trt.ElementWiseOperation.PROD)
        mask = self.reshape(self.cast(mask, self.dtype), (1, 1, length))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"roberta.encoder.layer.{layer}"
            module = f"layer.{layer}."
            normalized = x
            shared = self.quantized(x, [module + "attention.self." + name for name in ("query", "key", "value")])
            query, key, value = [self.reshape(self.linear(normalized, prefix + ".attention.self." + name, shared),
                                (length, self.heads, self.dim), (1, 0, 2)) for name in ("query", "key", "value")]
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[self.dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                                 trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (1, 0, 2)
            merged.reshape_dims = (length, width)
            x = self.norm(self.binary(self.linear(merged.get_output(0), prefix + ".attention.output.dense"), x),
                          prefix + ".attention.output.LayerNorm")
            intermediate = self.linear(x, prefix + ".intermediate.dense",
                                       self.quantized(x, [module + "intermediate.dense"]))
            intermediate = self.n.add_activation(intermediate, trt.ActivationType.GELU_ERF).get_output(0)
            x = self.binary(self.linear(intermediate, prefix + ".output.dense",
                                        self.quantized(intermediate, [module + "output.dense"])), x)
            # The same LayerNorm is used before the adapter and again after its residual.
            normalized = self.norm(x, prefix + ".output.LayerNorm")
            dense1, dense2 = (module + "output.adapter_modules.en_XX." + name for name in ("dense1", "dense2"))
            adapter = self.linear(normalized, "roberta.encoder." + dense1, self.quantized(normalized, [dense1]))
            adapter = self.n.add_activation(adapter, trt.ActivationType.GELU_ERF).get_output(0)
            adapter = self.linear(adapter, "roberta.encoder." + dense2, self.quantized(adapter, [dense2]))
            x = self.norm(self.binary(adapter, normalized), prefix + ".output.LayerNorm")
        x = self.cast(x, np.float32)
        x.name = "hidden_states"
        self.n.mark_output(x)


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quant_ctx=None):
    if quant_ctx is not None and precision != "fp16":
        raise ValueError(f"xmod FP8 needs precision fp16, got {precision!r}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(options)
    graph = Graph(network, config, weights, capacity, precision, quant_ctx)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("xmod TensorRT encoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("xmod does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("xmod does not support max_prefill_tokens")
    if request.task != "encoding" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("xmod requires encoding, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"xmod does not support {field}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8"):
        raise NotImplementedError(f"xmod supports quantization fp8 or none, got {quantization!r}")
    if quantization is not None and request.precision != "fp16":
        raise ValueError(f"xmod FP8 needs precision fp16, got {request.precision!r}")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    capacity = 256 if request.max_sequence_length is None else request.max_sequence_length
    if type(capacity) is not int or not 2 <= capacity <= config["max_position_embeddings"] - config["pad_token_id"] - 1:
        raise ValueError("xmod sequence capacity must fit checkpoint positions and include at least two tokens")
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    model = tokenizer.get("model")
    if (not isinstance(model, dict) or model.get("type", "Unigram") != "Unigram"
            or not isinstance(model.get("vocab"), list)):
        raise ValueError("xmod requires its upstream Unigram tokenizer")
    model["type"] = "Unigram"
    pre = tokenizer.get("pre_tokenizer") or {}
    stages = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(stages) != 2 or stages[0].get("type") != "WhitespaceSplit":
        raise ValueError("xmod requires WhitespaceSplit followed by Metaspace")
    meta = stages[1]
    if (
        meta.get("type") != "Metaspace"
        or meta.get("replacement") != "▁"
        or meta.get("prepend_scheme", "always") != "always"
        or meta.get("add_prefix_space", True) is not True
        or meta.get("split", True) is not True
    ):
        raise ValueError("xmod requires split Metaspace with its published prefix")
    weights = load_weights(root, config)
    quant_ctx = None
    if quantization is not None:
        from .quantization import build_quant_context

        quant_ctx = build_quant_context(config, weights, quantization)
    plan = compile_engine(config, weights, capacity, request.verbose, request.precision, quant_ctx)
    writer.set_header(family="xmod", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", plan)
    writer.add_bytes("tokenizer.json", json.dumps(tokenizer, ensure_ascii=False).encode("utf-8"))
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "adapter_language": "en_XX", "hidden_size": config["hidden_size"], "max_sequence_length": capacity, "pad_token_id": config["pad_token_id"]})
