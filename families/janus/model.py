# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Janus understanding vision tower and its complete language-space aligner."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "janus" or model.get("architectures") != [
        "JanusForConditionalGeneration"
    ]:
        raise ValueError("janus requires JanusForConditionalGeneration checkpoint metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("hidden_act") != "gelu"
        or cfg.get("num_channels") != 3
        or cfg.get("use_qk_norm", False)
        or not cfg.get("attention_bias", True)
    ):
        raise NotImplementedError(
            "janus supports the RGB exact-GELU tower without Q/K normalization"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "image_size",
        "patch_size",
        "num_image_tokens",
        "projection_dim",
        "depth",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"janus requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or cfg["image_size"] % cfg["patch_size"]
        or cfg["num_image_tokens"] != (cfg["image_size"] // cfg["patch_size"]) ** 2
    ):
        raise ValueError("janus attention heads, image patches, and token count disagree")
    if (
        not math.isfinite(cfg.get("layer_norm_eps", 0))
        or cfg.get("layer_norm_eps", 0) <= 0
        or not math.isfinite(cfg.get("mlp_ratio", 0))
        or not cfg.get("mlp_ratio", 0) > 0
    ):
        raise ValueError("janus requires positive norm epsilon and MLP expansion")
    size = cfg["image_size"]
    if (
        processor.get("size") != {"height": size, "width": size}
        or processor.get("resample") != 3
        or any(
            not processor.get(key, True)
            for key in ("do_resize", "do_pad", "do_rescale", "do_normalize")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "janus requires bicubic aspect-preserving resize, square padding, and normalized 1/255 pixels"
        )
    if (
        processor.get("image_mean") != [0.5] * 3
        or processor.get("image_std") != [0.5] * 3
        or processor.get("background_color", [127] * 3) != [127] * 3
    ):
        raise NotImplementedError(
            "janus supports the checkpoint's RGB normalization and gray background"
        )
    minimum = processor.get("min_size")
    if type(minimum) is not int or not 1 <= minimum <= size:
        raise ValueError("janus minimum resized side is outside its image bounds")
    return dict(cfg), dict(
        input_image_h=size,
        input_image_w=size,
        min_size=minimum,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        resample=3,
        outputs=[
            dict(name="image_features", channels=cfg["projection_dim"], stride=cfg["patch_size"])
        ],
    )


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    width, heads, size, patch = (
        cfg[k] for k in ("hidden_size", "num_attention_heads", "image_size", "patch_size")
    )
    grid, head_dim = size // patch, width // heads
    length = grid * grid

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix):
        return g.add_linear(network, source, weights[prefix + ".weight"], weights[prefix + ".bias"])

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = weights["vision_model.embeddings.patch_embedding.weight"]
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("janus patch weights disagree with checkpoint metadata")
    embedded = g.add_conv2d(
        network,
        pixels,
        kernel,
        weights["vision_model.embeddings.patch_embedding.bias"],
        stride=(patch, patch),
    )
    hidden = shuffle(embedded, (1, width, length), (0, 2, 1))
    positions = weights["vision_model.embeddings.position_embedding.weight"]
    if positions.shape != (length, width):
        raise ValueError("janus learned positions disagree with the image grid")
    hidden = g.add_sum(network, hidden, g.add_constant(network, (1, length, width), positions))
    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("janus encoder depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        q, k, v = [
            shuffle(
                linear(source, prefix + f".self_attn.{name}_proj"),
                (1, length, heads, head_dim),
                (0, 2, 1, 3),
            )
            for name in ("q", "k", "v")
        ]
        # A common key offset adds the same constant to all scores for a query.
        key_mean = network.add_reduce(k, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        k = network.add_elementwise(k, key_mean, trt.ElementWiseOperation.SUB).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = network.add_elementwise(
            scores,
            g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)),
            trt.ElementWiseOperation.PROD,
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        # Restore the value mean after the weighted sum, since probabilities sum to one.
        value_mean = network.add_reduce(v, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        centered_values = network.add_elementwise(
            v, value_mean, trt.ElementWiseOperation.SUB
        ).get_output(0)
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, centered_values, trt.MatrixOperation.NONE
        ).get_output(0)
        context = network.add_elementwise(
            context, value_mean, trt.ElementWiseOperation.SUM
        ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        hidden = g.add_sum(
            network,
            hidden,
            linear(shuffle(context, (1, length, width)), prefix + ".self_attn.projection_layer"),
        )
        inner = linear(norm(hidden, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        if inner.shape[-1] != int(width * cfg["mlp_ratio"]):
            raise ValueError("janus MLP expansion disagrees with metadata")
        hidden = g.add_sum(network, hidden, linear(g.add_gelu(network, inner), prefix + ".mlp.fc2"))
    hidden = norm(hidden, "vision_model.post_layernorm")
    hidden = linear(hidden, "aligner.fc1")
    layers = {int(k.split(".")[2]) for k in weights if k.startswith("aligner.hidden_layers.")}
    if layers != set(range(cfg["depth"] - 1)):
        raise ValueError("janus aligner depth disagrees with checkpoint")
    for index in range(cfg["depth"] - 1):
        hidden = linear(g.add_gelu(network, hidden), f"aligner.hidden_layers.{index}")
    if tuple(hidden.shape) != (1, length, cfg["projection_dim"]):
        raise ValueError("janus aligned features disagree with projection metadata")
    output = shuffle(hidden, (1, grid, grid, cfg["projection_dim"]), (0, 3, 1, 2))
    output.name = "image_features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("janus engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("janus supports image_to_spatial_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("janus supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("janus supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("janus does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("janus does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "janus image features do not support language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("janus image features use the checkpoint image resolution")
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix("model."): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith(("model.vision_model.", "model.aligner."))
    }
    if not weights:
        raise ValueError("janus checkpoint has no understanding vision weights")
    writer.set_header(family="janus", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
    # Match kMaxResizePixels in runtime/image_preprocess.cpp before decoding.
    writer.add_json(
        "image_input_limits.json", {"max_decoded_pixels": 32 << 20, "max_decode_bytes": 512 << 20}
    )
