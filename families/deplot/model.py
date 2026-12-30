# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deplot patch encoder and cached Pix2Struct table decoder.

Precision: bf16 (the default) runs the projections, the attention and the gated GELU of the
encoder and decoder in bfloat16; the patch embedding, the row and column embeddings, the
token embedding, the residual stream, the RMS-norm statistics, the attention masks with the
relative position bias (cast to bfloat16 for the scores) and the engine inputs and outputs
(including both caches) stay float32. fp32 runs every layer in float32 with TF32 off.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt

DEFAULT_PROMPT = "Generate underlying data table of the figure below:"
FONT_REVISION = "7f29c3755a0de4c552c4b474cef01d10eb3d5e8b"
# Work precision of the projections, the attention and the gated GELU (see the module docstring).
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


def relative_buckets(query_length, key_length, bidirectional, count, maximum):
    relative = np.arange(key_length)[None, :] - np.arange(query_length)[:, None]
    buckets = np.zeros_like(relative)
    if bidirectional:
        count //= 2
        buckets += (relative > 0) * count
        distance = np.abs(relative)
    else:
        distance = -np.minimum(relative, 0)
    exact = count // 2
    large = exact + (
        np.log(np.maximum(distance, exact) / exact) / np.log(maximum / exact) * (count - exact)
    ).astype(np.int32)
    return buckets + np.where(distance < exact, distance, np.minimum(large, count - 1))


class Graph:
    def __init__(self, network, config, weights, work=trt.float32, quant=None):
        self.n, self.c, self.w = network, config, weights
        self.work, self.quant = work, quant
        self.constants, self.cached = [], {}

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        if value.dtype == ml_dtypes.bfloat16:
            data = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        else:
            data = trt.Weights(value)
        return self.n.add_constant(value.shape, data).get_output(0)

    def weight(self, name, dtype=trt.float32):
        if dtype == trt.float32:
            if name not in self.cached:
                self.cached[name] = self.constant(self.w[name])
            return self.cached[name]
        if dtype != trt.bfloat16:
            raise ValueError(f"deplot work precision must be float32 or bfloat16, not {dtype}")
        if (name, dtype) not in self.cached:
            self.cached[name, dtype] = self.constant(self.w[name], ml_dtypes.bfloat16)
        return self.cached[name, dtype]

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def to_work(self, x):
        return self.cast(x, self.work)

    def to_float(self, x):
        return self.cast(x, trt.float32)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def scale(self, x, value):
        return self.binary(
            x, self.constant(np.full((1,) * len(x.shape), value)), trt.ElementWiseOperation.PROD
        )

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, start, size, (1,) * len(size)).get_output(0)

    def concat(self, values, axis=0):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)

    def linear(self, x, name):
        if self.quant is not None and self.quant.should_quantize(name):
            result = self.quant.matmul(self.n, x, name, self.w[name + ".weight"])
        else:
            result = self.n.add_matrix_multiply(
                x,
                trt.MatrixOperation.NONE,
                self.weight(name + ".weight", x.dtype),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        if name + ".bias" in self.w:
            bias = self.weight(name + ".bias", x.dtype)
            result = self.binary(result, self.reshape(bias, (1, -1)))
        return result

    def norm(self, x, name, epsilon, rms=False):
        source = x
        if not rms:
            mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
            source = self.binary(x, mean, trt.ElementWiseOperation.SUB)
        squared = self.binary(source, source, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[epsilon]]))
        deviation = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(source, deviation, trt.ElementWiseOperation.DIV)
        scaled = self.binary(
            normalized,
            self.reshape(self.weight(name + ".weight"), (1, -1)),
            trt.ElementWiseOperation.PROD,
        )
        return (
            scaled
            if rms
            else self.binary(scaled, self.reshape(self.weight(name + ".bias"), (1, -1)))
        )

    def activation(self, x, name):
        if name == "gelu":
            return self.n.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        if name in ("gelu_new", "gelu_pytorch_tanh"):
            return self.n.add_activation(x, trt.ActivationType.GELU_TANH).get_output(0)
        raise NotImplementedError(f"instructblip unsupported activation: {name}")

    def heads(self, x, heads):
        return self.reshape(x, (int(x.shape[0]), heads, int(x.shape[1]) // heads), (1, 0, 2))

    def attention(self, query, key, value, heads, mask=None, factor=1.0):
        q, k, v = [self.heads(x, heads) for x in (query, key, value)]
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if factor != 1:
            scores = self.scale(scores, factor)
        if mask is not None:
            scores = self.binary(scores, mask)
        probabilities = self.n.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (int(query.shape[0]), int(query.shape[1]))
        return merged.get_output(0)

    def key_mask(self, mask):
        invalid = self.binary(self.constant([1]), mask, trt.ElementWiseOperation.SUB)
        return self.to_work(self.reshape(self.scale(invalid, -1e9), (1, 1, int(mask.shape[0]))))

    def feedforward(self, hidden, prefix, epsilon, activation):
        normal = self.to_work(self.norm(hidden, prefix + ".layer_norm", epsilon, rms=True))
        gated = self.activation(self.linear(normal, prefix + ".DenseReluDense.wi_0"), activation)
        hidden_ff = self.binary(
            gated,
            self.linear(normal, prefix + ".DenseReluDense.wi_1"),
            trt.ElementWiseOperation.PROD,
        )
        return self.binary(
            hidden, self.to_float(self.linear(hidden_ff, prefix + ".DenseReluDense.wo"))
        )

    def encoder(self, patches, debug=False):
        cfg = self.c["vision_config"]
        flattened = self.n.add_input(
            "flattened_patches", trt.float32, (patches, cfg["patch_embed_hidden_size"] + 2)
        )
        mask = self.n.add_input("source_mask", trt.float32, (patches,))
        rows = self.reshape(self.slice(flattened, (0, 0), (patches, 1)), (patches,))
        columns = self.reshape(self.slice(flattened, (0, 1), (patches, 1)), (patches,))
        rows = self.n.add_cast(rows, trt.int32).get_output(0)
        columns = self.n.add_cast(columns, trt.int32).get_output(0)
        pixels = self.slice(flattened, (0, 2), (patches, cfg["patch_embed_hidden_size"]))
        x = self.linear(pixels, "encoder.embeddings.patch_projection")
        row = self.n.add_gather(
            self.weight("encoder.embeddings.row_embedder.weight"), rows, 0
        ).get_output(0)
        column = self.n.add_gather(
            self.weight("encoder.embeddings.column_embedder.weight"), columns, 0
        ).get_output(0)
        x = self.binary(self.binary(x, row), column)
        if debug:
            self.output(x, "patch_embeddings")
        additive = self.key_mask(mask)
        eps = cfg["layer_norm_eps"]
        for layer in range(cfg["num_hidden_layers"]):
            p = f"encoder.encoder.layer.{layer}"
            normal = self.to_work(self.norm(x, p + ".pre_attention_layer_norm", eps, rms=True))
            q, k, v = [
                self.linear(normal, p + ".attention." + name) for name in ("query", "key", "value")
            ]
            context = self.attention(q, k, v, cfg["num_attention_heads"], additive)
            x = self.binary(x, self.to_float(self.linear(context, p + ".attention.output")))
            normal = self.to_work(self.norm(x, p + ".pre_mlp_layer_norm", eps, rms=True))
            gate = self.activation(self.linear(normal, p + ".mlp.wi_0"), cfg["dense_act_fn"])
            hidden = self.binary(
                gate, self.linear(normal, p + ".mlp.wi_1"), trt.ElementWiseOperation.PROD
            )
            x = self.binary(x, self.to_float(self.linear(hidden, p + ".mlp.wo")))
        x = self.norm(x, "encoder.layernorm", eps, rms=True)
        if debug:
            self.output(x, "encoder_hidden_state")
        x = self.to_work(x)
        for layer in range(self.c["text_config"]["num_layers"]):
            p = f"decoder.layer.{layer}.encoder_decoder_attention.attention"
            self.output(self.to_float(self.linear(x, p + ".key")), f"cross_k_{layer}")
            self.output(self.to_float(self.linear(x, p + ".value")), f"cross_v_{layer}")

    def decoder(self, patches, capacity):
        cfg = self.c["text_config"]
        eps = cfg["layer_norm_epsilon"]
        inner = cfg["num_heads"] * cfg["d_kv"]
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        source_mask = self.n.add_input("source_mask", trt.float32, (patches,))
        x = self.n.add_gather(self.weight("decoder.embed_tokens.weight"), ids, 0).get_output(0)
        indices = self.constant(np.arange(capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.scale(future, -1e9), (1, 1, capacity))
        buckets = relative_buckets(
            capacity,
            capacity,
            False,
            cfg["relative_attention_num_buckets"],
            cfg["relative_attention_max_distance"],
        )
        table = self.w["decoder.layer.0.self_attention.attention.relative_attention_bias.weight"]
        bias = table[buckets].transpose(0, 2, 1).copy()
        bias = self.n.add_gather(self.constant(bias), position, 0).get_output(0)
        bias = self.reshape(bias, (cfg["num_heads"], 1, capacity))
        mask = self.to_work(self.binary(mask, bias))
        insert = self.reshape(
            self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (capacity, 1)
        )
        for layer in range(cfg["num_layers"]):
            p = f"decoder.layer.{layer}"
            normal = self.to_work(self.norm(x, p + ".self_attention.layer_norm", eps, rms=True))
            query = self.linear(normal, p + ".self_attention.attention.query")
            cached = []
            for component, projection in (("k", "key"), ("v", "value")):
                current = self.linear(normal, p + ".self_attention.attention." + projection)
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (capacity, inner))
                present = self.n.add_select(insert, self.to_float(current), past).get_output(0)
                self.output(present, f"present_{component}_{layer}")
                cached.append(self.to_work(present))
            context = self.attention(query, *cached, cfg["num_heads"], mask)
            x = self.binary(
                x, self.to_float(self.linear(context, p + ".self_attention.attention.output"))
            )
            normal = self.to_work(
                self.norm(x, p + ".encoder_decoder_attention.layer_norm", eps, rms=True)
            )
            query = self.linear(normal, p + ".encoder_decoder_attention.attention.query")
            cross = [
                self.to_work(
                    self.n.add_input(f"cross_{name}_{layer}", trt.float32, (patches, inner))
                )
                for name in ("k", "v")
            ]
            context = self.attention(query, *cross, cfg["num_heads"], self.key_mask(source_mask))
            x = self.binary(
                x,
                self.to_float(
                    self.linear(context, p + ".encoder_decoder_attention.attention.output")
                ),
            )
            x = self.feedforward(x, p + ".mlp", eps, cfg["dense_act_fn"])
        x = self.to_work(self.norm(x, "decoder.final_layer_norm", eps, rms=True))
        self.output(self.to_float(self.linear(x, "decoder.lm_head")), "logits")


def compile_engine(
    config,
    weights,
    patches,
    capacity,
    mode,
    verbose=False,
    debug=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        from families.deplot.quantization import configure_fp8_build

        configure_fp8_build(options)
    graph = Graph(network, config, weights, WORK_TYPES[precision], quant)
    if mode == "encoder":
        graph.encoder(patches, debug)
    elif mode == "decoder":
        graph.decoder(patches, capacity)
    else:
        raise ValueError("deplot engine mode must be encoder or decoder")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"deplot TensorRT {mode} build failed")
    del graph, network, options, builder
    gc.collect()
    return bytes(plan)


def resolve_config(raw):
    if raw.get("model_type") != "pix2struct":
        raise ValueError("deplot requires a Pix2Struct checkpoint")
    config = dict(raw)
    config["vision_config"] = {
        "d_kv": 64,
        "layer_norm_eps": 1e-6,
        "dense_act_fn": "gelu_new",
        "seq_len": 4096,
        **raw.get("vision_config", {}),
    }
    config["text_config"] = {
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
        "dense_act_fn": "gelu_new",
        "eos_token_id": 1,
        "pad_token_id": 0,
        **raw.get("text_config", {}),
    }
    vision, text = config["vision_config"], config["text_config"]
    for part, names in (
        (
            vision,
            (
                "hidden_size",
                "d_ff",
                "d_kv",
                "num_attention_heads",
                "num_hidden_layers",
                "patch_embed_hidden_size",
                "seq_len",
            ),
        ),
        (text, ("hidden_size", "d_ff", "d_kv", "num_heads", "num_layers", "vocab_size")),
    ):
        for name in names:
            if type(part.get(name)) is not int or part[name] <= 0:
                raise ValueError(f"deplot requires positive integer {name}")
        if part["dense_act_fn"] != "gelu_new":
            raise NotImplementedError("deplot requires checkpoint gated tanh GELU")
    if text.get("tie_word_embeddings", False):
        raise NotImplementedError("deplot requires separate decoder embedding and output weights")
    return config


def required_shapes(config):
    vision, text = config["vision_config"], config["text_config"]
    vh, th = vision["hidden_size"], text["hidden_size"]
    shapes = {
        "encoder.embeddings.patch_projection.weight": (vh, vision["patch_embed_hidden_size"]),
        "encoder.embeddings.patch_projection.bias": (vh,),
        "encoder.embeddings.row_embedder.weight": (vision["seq_len"], vh),
        "encoder.embeddings.column_embedder.weight": (vision["seq_len"], vh),
        "encoder.layernorm.weight": (vh,),
        "decoder.embed_tokens.weight": (text["vocab_size"], th),
        "decoder.lm_head.weight": (text["vocab_size"], th),
        "decoder.final_layer_norm.weight": (th,),
        "decoder.layer.0.self_attention.attention.relative_attention_bias.weight": (
            text["relative_attention_num_buckets"],
            text["num_heads"],
        ),
    }
    inner = vision["num_attention_heads"] * vision["d_kv"]
    for layer in range(vision["num_hidden_layers"]):
        p = f"encoder.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            shapes[p + ".attention." + name + ".weight"] = (inner, vh)
        shapes[p + ".attention.output.weight"] = (vh, inner)
        for name in ("pre_attention_layer_norm", "pre_mlp_layer_norm"):
            shapes[p + "." + name + ".weight"] = (vh,)
        for name in ("wi_0", "wi_1"):
            shapes[p + ".mlp." + name + ".weight"] = (vision["d_ff"], vh)
        shapes[p + ".mlp.wo.weight"] = (vh, vision["d_ff"])
    inner = text["num_heads"] * text["d_kv"]
    for layer in range(text["num_layers"]):
        p = f"decoder.layer.{layer}"
        for module in ("self_attention", "encoder_decoder_attention"):
            for name in ("query", "key", "value"):
                source = vh if module == "encoder_decoder_attention" and name != "query" else th
                shapes[p + f".{module}.attention.{name}.weight"] = (inner, source)
            shapes[p + f".{module}.attention.output.weight"] = (th, inner)
            shapes[p + f".{module}.layer_norm.weight"] = (th,)
        shapes[p + ".mlp.layer_norm.weight"] = (th,)
        for name in ("wi_0", "wi_1"):
            shapes[p + f".mlp.DenseReluDense.{name}.weight"] = (text["d_ff"], th)
        shapes[p + ".mlp.DenseReluDense.wo.weight"] = (th, text["d_ff"])
    return shapes


def load_weights(root, config):
    weights = {}
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        keys = set(source.keys())
        for name, shape in required_shapes(config).items():
            if name not in keys or tuple(source.get_slice(name).get_shape()) != shape:
                raise ValueError(f"deplot invalid checkpoint tensor {name}, expected {shape}")
            weights[name] = source.get_tensor(name).astype(np.float32, copy=False)
    return weights


def font_path():
    from huggingface_hub import hf_hub_download

    return hf_hub_download("ybelkada/fonts", "Arial.TTF", revision=FONT_REVISION)


def header_image():
    from transformers.models.pix2struct.image_processing_pix2struct import render_text

    # The published Deplot question is fixed for chart-to-table conversion.
    # Render it once while building; native inference consumes its RGB raster.
    return np.asarray(render_text(DEFAULT_PROMPT, font_path=font_path()), dtype=np.uint8)


def tokenizer_bytes(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
    return tokenizer.backend_tokenizer.to_str().encode()


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("deplot does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deplot does not support max_prefill_tokens")
    if request.task != "images_text_to_text" or request.backend != "trt":
        raise ValueError("deplot requires images_text_to_text and backend=trt")
    precision = str(request.precision).lower()
    if precision not in WORK_TYPES:
        raise ValueError(f"deplot builds precision {sorted(WORK_TYPES)}, not {request.precision}")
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
            raise NotImplementedError(f"deplot does not support {field}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError(f"deplot supports quantization none or fp8, not {quantization}")
    if quantization == "fp8" and precision != "bf16":
        raise ValueError("deplot FP8 needs precision bf16")
    root = Path(request.model_dir)
    config = resolve_config(json.loads((root / "config.json").read_text()))
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if (
        not processor.get("is_vqa")
        or not processor.get("do_normalize")
        or processor.get("patch_size") != {"height": 16, "width": 16}
    ):
        raise NotImplementedError(
            "deplot requires the published VQA header and 16-pixel normalized patches"
        )
    patches = processor["max_patches"]
    if type(patches) is not int or patches <= 0 or patches > config["vision_config"]["seq_len"]:
        raise ValueError("deplot patch capacity exceeds checkpoint position embeddings")
    capacity = request.max_sequence_length or 256
    weights = load_weights(root, config)
    quant = None
    if quantization == "fp8":
        from families.deplot.quantization import make_quant_context

        quant = make_quant_context(weights, config)
    header = header_image()
    writer.set_header(family="deplot", task=request.task, backend=request.backend)
    for mode in ("encoder", "decoder"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                config,
                weights,
                patches,
                capacity,
                mode,
                request.verbose,
                precision=precision,
                quant=quant,
            ),
        )
    writer.add_bytes("tokenizer.json", tokenizer_bytes(root))
    writer.add_bytes("header.rgb", header.tobytes())
    text = config["text_config"]
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "fixed_prompt": DEFAULT_PROMPT,
            "max_patches": patches,
            "patch_size": 16,
            "header_height": header.shape[0],
            "header_width": header.shape[1],
            "decoder_capacity": capacity,
            "num_layers": text["num_layers"],
            "kv_width": text["num_heads"] * text["d_kv"],
            "vocab_size": text["vocab_size"],
            "decoder_start_token_id": config.get("decoder_start_token_id", 0),
            "eos_token_id": text["eos_token_id"],
        },
    )
