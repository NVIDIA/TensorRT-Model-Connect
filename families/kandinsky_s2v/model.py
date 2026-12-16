# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete Kandinsky S2V CLIP prompt encoder, using the published pipeline component."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root, max_sequence_length=None):
    root = Path(root)
    pipeline = json.loads((root / "modular_model_index.json").read_text())
    cfg = json.loads((root / "text_encoder_2/config.json").read_text())
    if (
        pipeline.get("_class_name") != "KandinskyS2VDistilledModularPipeline"
        or pipeline.get("text_encoder_2", [])[:2] != ["transformers", "CLIPTextModel"]
        or pipeline.get("transformer", [])[:2] != ["diffusers", "KandinskyS2VTransformer3DModel"]
    ):
        raise ValueError(
            "kandinsky_s2v requires the distilled S2V pipeline and its CLIP prompt component"
        )
    if cfg.get("model_type") != "clip_text_model" or cfg.get("architectures") != ["CLIPTextModel"]:
        raise ValueError("kandinsky_s2v requires CLIPTextModel component metadata")
    if cfg.get("hidden_act") != "quick_gelu" or cfg.get("add_cross_attention", False):
        raise NotImplementedError(
            "kandinsky_s2v supports the checkpoint's QuickGELU causal CLIP encoder"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_hidden_layers",
        "max_position_embeddings",
        "vocab_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"kandinsky_s2v requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("kandinsky_s2v attention heads disagree with hidden size")
    eps = cfg.get("layer_norm_eps")
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("kandinsky_s2v layer normalization epsilon must be positive and finite")
    maximum = cfg["max_position_embeddings"] if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("kandinsky_s2v token profile exceeds CLIP position capacity")
    return dict(cfg, max_sequence_length=maximum)


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    maximum, width, heads = (
        cfg[k] for k in ("max_sequence_length", "hidden_size", "num_attention_heads")
    )
    dim = width // heads
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids"):
        profile.set_shape(name, (1, 1), (1, min(32, maximum)), (1, maximum))
    settings.add_optimization_profile(profile)

    def constant(value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        return network.add_constant(value.shape, value).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(source, prefix):
        result = network.add_matrix_multiply(
            source,
            trt.MatrixOperation.NONE,
            constant(weights[prefix + ".weight"][None]),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return add(result, constant(weights[prefix + ".bias"].reshape(1, 1, -1)))

    def norm(source, prefix):
        gamma = constant(weights[prefix + ".weight"].reshape(1, 1, width))
        beta = constant(weights[prefix + ".bias"].reshape(1, 1, width))
        layer = network.add_normalization_v2(source, gamma, beta, 1 << 2)
        layer.epsilon = cfg["layer_norm_eps"]
        return layer.get_output(0)

    hidden = network.add_gather(
        constant(weights["text_model.embeddings.token_embedding.weight"]), ids, 0
    ).get_output(0)
    hidden = add(
        hidden,
        network.add_gather(
            constant(weights["text_model.embeddings.position_embedding.weight"]), positions, 0
        ).get_output(0),
    )
    rows = shuffle(positions, (-1,))
    distance = np.arange(maximum)[:, None] - np.arange(maximum)[None]
    mask = constant(np.where(distance < 0, np.finfo(np.float32).min, 0.0))
    mask = network.add_gather(mask, rows, 0).get_output(0)
    mask = network.add_gather(mask, rows, 1).get_output(0)
    mask = network.add_shuffle(mask)
    shape = network.add_shape(mask.get_input(0)).get_output(0)
    shape = network.add_cast(shape, trt.int32).get_output(0)
    dimensions = network.add_concatenation([constant([1, 1], np.int32), shape])
    dimensions.axis = 0
    mask.set_input(1, dimensions.get_output(0))
    mask = mask.get_output(0)
    found = {int(k.split(".")[3]) for k in weights if k.startswith("text_model.encoder.layers.")}
    if found != set(range(cfg["num_hidden_layers"])):
        raise ValueError("kandinsky_s2v CLIP encoder depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"text_model.encoder.layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".self_attn.{name}_proj"), (0, 0, heads, dim), (0, 2, 1, 3)
            )
            for name in ("q", "k", "v")
        ]
        q = multiply(q, constant(np.full((1, 1, 1, 1), dim**-0.5)))
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(add(scores, mask))
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        hidden = add(hidden, linear(merged.get_output(0), prefix + ".self_attn.out_proj"))
        activated = linear(norm(hidden, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        gate = network.add_activation(
            multiply(activated, constant(np.full((1, 1, 1), 1.702))), trt.ActivationType.SIGMOID
        ).get_output(0)
        hidden = add(hidden, linear(multiply(activated, gate), prefix + ".mlp.fc2"))
    hidden = norm(hidden, "text_model.final_layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("kandinsky_s2v engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("kandinsky_s2v supports text_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("kandinsky_s2v supports unquantized fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky_s2v does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("kandinsky_s2v does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("kandinsky_s2v supports one sequence on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.mtp_seq_len,
            request.video_num_frames,
            request.image_height,
            request.image_width,
        )
    ):
        raise NotImplementedError(
            "kandinsky_s2v prompt features have no video or image build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.torch import load_file

    tensors = load_file(
        str(Path(request.model_dir) / "text_encoder_2/model.safetensors"), device="cpu"
    )
    weights = {
        "text_model." + name.removeprefix("text_model."): tensor.float().numpy()
        for name, tensor in tensors.items()
    }
    writer.set_header(family="kandinsky_s2v", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json", {k: cfg[k] for k in ("max_sequence_length", "hidden_size", "vocab_size")}
    )
