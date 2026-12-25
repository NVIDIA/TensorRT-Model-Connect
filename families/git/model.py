# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GIT's CLIP vision tower, bidirectional visual prefix, and cached caption decoder.

The projections, the attention matrix products, the word embedding table and the LM head run in
the build precision (fp16 by default, or FP32). The patch convolution, the embedding sums, the
residual stream, the layer norms, the activations, the masked softmax and every engine input and
output (including the key/value cache) stay FP32 in every precision.
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

PRECISIONS = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}


def geometry(config):
    if config.get("model_type") != "git":
        raise ValueError("git requires model_type=git")
    for side, fields in ((config, ("hidden_size", "num_attention_heads", "num_hidden_layers", "intermediate_size",
                                   "vocab_size", "max_position_embeddings")),
                         (config.get("vision_config", {}), ("hidden_size", "num_attention_heads", "num_hidden_layers",
                                                           "intermediate_size", "image_size", "patch_size", "num_channels"))):
        for key in fields:
            if type(side.get(key)) is not int or side[key] <= 0:
                raise ValueError(f"git requires positive integer {key}")
        if side["hidden_size"] % side["num_attention_heads"]:
            raise ValueError("git hidden widths must be divisible by their attention head counts")
    vision = config["vision_config"]
    if vision["image_size"] % vision["patch_size"] or vision["num_channels"] != 3:
        raise ValueError("git requires an integral RGB patch grid")
    if config.get("hidden_act") != "gelu" or vision.get("hidden_act") != "quick_gelu":
        raise NotImplementedError("git requires text GELU and vision QuickGELU")
    if config.get("position_embedding_type", "absolute") != "absolute" or config.get("num_image_with_embedding") is not None:
        raise NotImplementedError("git supports one image and absolute text positions")
    return (vision["image_size"] // vision["patch_size"]) ** 2 + 1


def required_shapes(config):
    patches = geometry(config)
    width, vision = config["hidden_size"], config["vision_config"]
    vw, patch = vision["hidden_size"], vision["patch_size"]
    shapes = {"git.embeddings.word_embeddings.weight": (config["vocab_size"], width),
              "git.embeddings.position_embeddings.weight": (config["max_position_embeddings"], width),
              "git.image_encoder.vision_model.embeddings.class_embedding": (vw,),
              "git.image_encoder.vision_model.embeddings.position_embedding.weight": (patches, vw),
              "git.image_encoder.vision_model.embeddings.patch_embedding.weight": (vw, 3, patch, patch),
              "output.weight": (config["vocab_size"], width), "output.bias": (config["vocab_size"],)}

    def norm(name, size):
        shapes[name + ".weight"] = shapes[name + ".bias"] = (size,)

    def linear(name, output, source):
        shapes[name + ".weight"], shapes[name + ".bias"] = (output, source), (output,)

    norm("git.embeddings.LayerNorm", width)
    norm("git.image_encoder.vision_model.pre_layrnorm", vw)
    norm("git.image_encoder.vision_model.post_layernorm", vw)
    linear("git.visual_projection.visual_projection.0", width, vw)
    norm("git.visual_projection.visual_projection.1", width)
    for layer in range(vision["num_hidden_layers"]):
        prefix = f"git.image_encoder.vision_model.encoder.layers.{layer}"
        for name in ("layer_norm1", "layer_norm2"):
            norm(prefix + "." + name, vw)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(prefix + ".self_attn." + name, vw, vw)
        linear(prefix + ".mlp.fc1", vision["intermediate_size"], vw)
        linear(prefix + ".mlp.fc2", vw, vision["intermediate_size"])
    for layer in range(config["num_hidden_layers"]):
        prefix = f"git.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            linear(prefix + ".attention.self." + name, width, width)
        linear(prefix + ".attention.output.dense", width, width)
        norm(prefix + ".attention.output.LayerNorm", width)
        linear(prefix + ".intermediate.dense", config["intermediate_size"], width)
        linear(prefix + ".output.dense", width, config["intermediate_size"])
        norm(prefix + ".output.LayerNorm", width)
    return shapes


def load_weights(root, config):
    shapes, weights = required_shapes(config), {}
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        keys = set(source.keys())
        for name, shape in shapes.items():
            if name not in keys or tuple(source.get_slice(name).get_shape()) != shape:
                raise ValueError(f"git missing or invalid checkpoint tensor: {name}, expected {shape}")
            weights[name] = source.get_tensor(name).astype(np.float32)
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp32"):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.dtype, self.np_dtype = PRECISIONS[precision]
        self.patches = geometry(config)
        self.constants = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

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

    def linear(self, x, name, dtype=trt.float32):
        """``x @ weight.T + bias`` in the build precision, returned as ``dtype``."""
        x = self.n.add_matrix_multiply(self.cast(x, self.dtype), trt.MatrixOperation.NONE,
                                       self.constant(self.w[name + ".weight"].T, self.np_dtype),
                                       trt.MatrixOperation.NONE).get_output(0)
        return self.cast(self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1), self.np_dtype)), dtype)

    def norm(self, x, name, epsilon=None):
        layer = self.n.add_normalization(x, self.constant(self.w[name + ".weight"].reshape(1, -1)),
                                        self.constant(self.w[name + ".bias"].reshape(1, -1)), 1 << 1)
        layer.epsilon = self.c["layer_norm_eps"] if epsilon is None else epsilon
        return layer.get_output(0)

    def attention(self, query, key, value, query_length, key_length, heads, width, mask=None, vision=False):
        dim = width // heads
        query, key, value = [self.reshape(tensor, (length, heads, dim), (1, 0, 2))
                             for tensor, length in ((query, query_length), (key, key_length), (value, key_length))]
        query, key, value = [self.cast(tensor, self.dtype) for tensor in (query, key, value)]
        scores = self.cast(self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key,
                                                      trt.MatrixOperation.TRANSPOSE).get_output(0), trt.float32)
        scores = self.binary(scores, self.constant([[[dim ** (-0.5 if vision else 0.5)]]]),
                             trt.ElementWiseOperation.PROD if vision else trt.ElementWiseOperation.DIV)
        if mask is not None:
            scores = self.binary(scores, mask)
        probabilities = self.n.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(self.cast(probabilities.get_output(0), self.dtype), trt.MatrixOperation.NONE, value,
                                             trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose, merged.reshape_dims = (1, 0, 2), (query_length, width)
        return merged.get_output(0)

    def vision(self):
        config = self.c["vision_config"]
        width, size, patch = config["hidden_size"], config["image_size"], config["patch_size"]
        pixels = self.n.add_input("pixel_values", trt.float32, (1, 3, size, size))
        prefix = "git.image_encoder.vision_model"
        convolution = self.n.add_convolution_nd(pixels, width, (patch, patch),
            trt.Weights(self.w[prefix + ".embeddings.patch_embedding.weight"]), trt.Weights())
        convolution.stride_nd = (patch, patch)
        patches = self.reshape(convolution.get_output(0), (width, self.patches - 1), (1, 0))
        tokens = self.n.add_concatenation([self.constant(self.w[prefix + ".embeddings.class_embedding"].reshape(1, -1)), patches])
        tokens.axis = 0
        x = self.binary(tokens.get_output(0), self.constant(self.w[prefix + ".embeddings.position_embedding.weight"]))
        x = self.norm(x, prefix + ".pre_layrnorm", config["layer_norm_eps"])
        for layer in range(config["num_hidden_layers"]):
            name = prefix + f".encoder.layers.{layer}"
            normal = self.norm(x, name + ".layer_norm1", config["layer_norm_eps"])
            query, key, value = [self.linear(normal, name + ".self_attn." + component, self.dtype)
                                 for component in ("q_proj", "k_proj", "v_proj")]
            context = self.attention(query, key, value, self.patches, self.patches, config["num_attention_heads"], width,
                                     vision=True)
            x = self.binary(x, self.linear(context, name + ".self_attn.out_proj"))
            intermediate = self.linear(self.norm(x, name + ".layer_norm2", config["layer_norm_eps"]), name + ".mlp.fc1")
            gate = self.n.add_activation(self.binary(intermediate, self.constant([[1.702]]), trt.ElementWiseOperation.PROD),
                                          trt.ActivationType.SIGMOID).get_output(0)
            intermediate = self.binary(intermediate, gate, trt.ElementWiseOperation.PROD)
            x = self.binary(x, self.linear(intermediate, name + ".mlp.fc2"))
        x = self.norm(x, prefix + ".post_layernorm", config["layer_norm_eps"])
        x = self.norm(self.linear(x, "git.visual_projection.visual_projection.0"),
                      "git.visual_projection.visual_projection.1", config["layer_norm_eps"])
        x.name = "visual_features"
        self.n.mark_output(x)

    def text_layer(self, x, context, prefix):
        x = self.norm(self.binary(x, self.linear(context, prefix + ".attention.output.dense")),
                      prefix + ".attention.output.LayerNorm")
        intermediate = self.n.add_activation(self.linear(x, prefix + ".intermediate.dense"),
                                              trt.ActivationType.GELU_ERF).get_output(0)
        return self.norm(self.binary(x, self.linear(intermediate, prefix + ".output.dense")), prefix + ".output.LayerNorm")

    def prefill(self):
        width, heads = self.c["hidden_size"], self.c["num_attention_heads"]
        x = self.n.add_input("visual_features", trt.float32, (self.patches, width))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"git.encoder.layer.{layer}"
            query, key, value = [self.linear(x, prefix + ".attention.self." + component, self.dtype)
                                 for component in ("query", "key", "value")]
            for component, tensor in (("k", key), ("v", value)):
                tensor = self.cast(tensor, trt.float32)
                tensor.name = f"visual_{component}_{layer}"
                self.n.mark_output(tensor)
            context = self.attention(query, key, value, self.patches, self.patches, heads, width)
            x = self.text_layer(x, context, prefix)
        x.name = "visual_hidden_states"
        self.n.mark_output(x)

    def decoder(self):
        width, heads = self.c["hidden_size"], self.c["num_attention_heads"]
        total = self.patches + self.capacity
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        x = self.cast(self.n.add_gather(self.constant(self.w["git.embeddings.word_embeddings.weight"], self.np_dtype),
                                        ids, 0).get_output(0), trt.float32)
        positions = self.n.add_gather(self.constant(self.w["git.embeddings.position_embeddings.weight"]), position, 0).get_output(0)
        x = self.norm(self.binary(x, positions), "git.embeddings.LayerNorm")
        absolute = self.binary(position, self.constant([self.patches], np.int32))
        indices = self.constant(np.arange(total), np.int32)
        future = self.n.add_cast(self.binary(indices, absolute, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, total))
        insert = self.reshape(self.binary(indices, absolute, trt.ElementWiseOperation.EQUAL), (total, 1))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"git.encoder.layer.{layer}"
            query, key, value = [self.linear(x, prefix + ".attention.self." + component, self.dtype)
                                 for component in ("query", "key", "value")]
            cached = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (total, width))
                present = self.n.add_select(insert, self.cast(current, trt.float32), past).get_output(0)
                present.name = f"present_{component}_{layer}"
                self.n.mark_output(present)
                cached.append(present)
            x = self.text_layer(x, self.attention(query, *cached, 1, total, heads, width, mask), prefix)
        logits = self.linear(x, "output")
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, component, verbose=False, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights, capacity, precision)
    getattr(graph, component)()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"git TensorRT {component} build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("git does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("git does not support max_prefill_tokens")
    if (request.task != "vision_language_generation" or request.precision not in PRECISIONS
            or request.backend != "trt"):
        raise ValueError("git requires vision_language_generation, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"git does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("git does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    patches = geometry(config)
    capacity = 128 if request.max_sequence_length is None else request.max_sequence_length
    if not 2 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("git sequence capacity must allow a prefix and a continuation")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    vision = config["vision_config"]
    if not all(processor.get(name, True) for name in ("do_resize", "do_center_crop", "do_normalize", "do_rescale")) or processor.get("resample") != 3:
        raise NotImplementedError("git requires its bicubic CLIP resize, center crop and channel normalization")
    if processor.get("rescale_factor", 1 / 255) != 1 / 255 or processor["crop_size"] != {"height": vision["image_size"], "width": vision["image_size"]}:
        raise ValueError("git processor crop or rescale disagrees with the checkpoint")
    shortest_edge = processor.get("size", {}).get("shortest_edge")
    if type(shortest_edge) is not int or shortest_edge < vision["image_size"]:
        raise ValueError("git resize cannot cover the center crop")
    weights = load_weights(root, config)
    writer.set_header(family="git", task=request.task, backend=request.backend)
    for component in ("vision", "prefill", "decoder"):
        writer.add_bytes(component + ".plan",
                         compile_engine(config, weights, capacity, component, request.verbose, request.precision))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "hidden_size": config["hidden_size"],
        "num_layers": config["num_hidden_layers"], "visual_tokens": patches, "max_sequence_length": capacity,
        "vocab_size": config["vocab_size"], "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"],
        "image_size": vision["image_size"], "shortest_edge": shortest_edge,
        "image_mean": processor["image_mean"], "image_std": processor["image_std"], "resample": 3})
