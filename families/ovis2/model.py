# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ovis2 vision encoder, soft visual tokenizer, and visual embedding table.

The default fp16 engine keeps fp16 weights, residual stream, attention and projections.
Every RMS norm, the classifier LayerNorm and the softmax over the visual vocabulary run in
float32, and the image input and the feature output stay float32, so the runtime does not
depend on the precision. ``precision="fp32"`` builds the same network in float32.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "ovis2" or model.get("architectures") != [
        "Ovis2ForConditionalGeneration"
    ]:
        raise ValueError("ovis2 requires Ovis2ForConditionalGeneration metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("hidden_act") != "silu"
        or cfg.get("qkv_bias", False)
        or cfg.get("mlp_bias", False)
        or cfg.get("drop_cls_token", False)
        or cfg.get("use_indicators", False)
        or cfg.get("tokenize_function") != "softmax"
        or cfg.get("hidden_stride") != 2
        or cfg.get("num_channels", 3) != 3
    ):
        raise NotImplementedError(
            "ovis2 supports the bias-free SiLU tower with stride-two soft visual tokens"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "patch_size",
        "image_size",
        "vocab_size",
        "num_visual_indicator_tokens",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"ovis2 requires a positive integer {key}")
    size, patch, width, heads = (
        cfg[k] for k in ("image_size", "patch_size", "hidden_size", "num_attention_heads")
    )
    if (
        width % heads
        or size % (patch * cfg["hidden_stride"])
        or cfg["vocab_size"] <= cfg["num_visual_indicator_tokens"]
    ):
        raise ValueError("ovis2 image patches, attention heads, or vocabulary disagree")
    projection = model["hidden_size"]
    if (
        type(projection) is not int
        or projection < 1
        or projection != model["text_config"]["hidden_size"]
    ):
        raise ValueError("ovis2 visual and language projection dimensions disagree")
    if not math.isfinite(cfg.get("rms_norm_eps", 0)) or cfg.get("rms_norm_eps", 0) <= 0:
        raise ValueError("ovis2 normalization epsilon must be positive and finite")
    if (
        processor.get("size") != dict(height=size, width=size)
        or processor.get("resample") != 3
        or not all(
            processor.get(k, True)
            for k in ("do_resize", "do_convert_rgb", "do_rescale", "do_normalize")
        )
        or not processor.get("crop_to_patches")
        or processor.get("min_patches") != 1
        or processor.get("max_patches") != 12
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("ovis2 requires the checkpoint's single-canvas RGB processor")
    mean, std = processor.get("image_mean"), processor.get("image_std")
    if mean != [0.48145466, 0.4578275, 0.40821073] or std != [0.26862954, 0.26130258, 0.27577711]:
        raise NotImplementedError("ovis2 requires the checkpoint CLIP normalization")
    return dict(cfg, projection_dim=projection), dict(
        input_image_h=size,
        input_image_w=size,
        image_mean=mean,
        image_std=std,
        outputs=[
            dict(name="image_features", channels=projection, stride=patch * cfg["hidden_stride"])
        ],
    )


PRECISIONS = ("fp16", "fp32")


def build_engine(weights, cfg, *, precision="fp16", verbose=False):
    if precision not in PRECISIONS:
        raise ValueError(f"ovis2 builds fp16 or fp32 engines, got {precision}")
    work = trt.float16 if precision == "fp16" else trt.float32
    work_np = np.float16 if precision == "fp16" else np.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    size, patch, width, heads = (
        cfg[k] for k in ("image_size", "patch_size", "hidden_size", "num_attention_heads")
    )
    length, head_dim = (size // patch) ** 2, width // heads

    def constant(values, dtype=None):
        values = np.ascontiguousarray(values, dtype=dtype or work_np)
        return network.add_constant(values.shape, values).get_output(0)

    def scalar(value, rank, dtype=None):
        return constant(np.full((1,) * rank, value), dtype)

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    def operation(a, b, op):
        return network.add_elementwise(a, b, op).get_output(0)

    def add(a, b):
        return operation(a, b, trt.ElementWiseOperation.SUM)

    def multiply(a, b):
        return operation(a, b, trt.ElementWiseOperation.PROD)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(source, prefix):
        rank = len(source.shape)
        weight = weights[prefix + ".weight"]
        table = constant(weight.reshape((1,) * (rank - 2) + weight.shape))
        output = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if prefix + ".bias" in weights:
            output = add(
                output, constant(weights[prefix + ".bias"].reshape((1,) * (rank - 1) + (-1,)))
            )
        return output

    def rms(source, prefix):
        # The whole norm runs in float32: fp16 squares of the residual stream overflow.
        rank = len(source.shape)
        source = cast(source, trt.float32)
        squared = multiply(source, source)
        mean = network.add_reduce(
            squared, trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        deviation = network.add_unary(
            add(mean, scalar(cfg["rms_norm_eps"], rank, np.float32)), trt.UnaryOperation.SQRT
        ).get_output(0)
        inverse = network.add_unary(deviation, trt.UnaryOperation.RECIP).get_output(0)
        normalized = multiply(source, inverse)
        scale = weights[prefix + ".weight"].reshape((1,) * (rank - 1) + (width,))
        return cast(multiply(normalized, constant(scale, np.float32)), work)

    def heads_layout(source, rows):
        return shuffle(source, (1, rows, heads, head_dim), (0, 2, 1, 3))

    def attention(q, k, v, rows):
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, scalar(head_dim**-0.5, 4))
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        output = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        output = shuffle(output, (1, heads, rows, head_dim), (0, 2, 1, 3))
        return shuffle(output, (1, rows, width))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = np.ascontiguousarray(
        weights["vision_tower.transformer.embeddings.patch_embedding.weight"], dtype=work_np
    )
    bias = np.ascontiguousarray(
        weights["vision_tower.transformer.embeddings.patch_embedding.bias"], dtype=work_np
    )
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("ovis2 patch weights disagree with its metadata")
    embedded = network.add_convolution_nd(
        cast(pixels, work), width, (patch, patch), trt.Weights(kernel), trt.Weights(bias)
    )
    embedded.stride_nd = (patch, patch)
    hidden = shuffle(embedded.get_output(0), (1, width, length), (0, 2, 1))
    hidden = rms(hidden, "vision_tower.transformer.embeddings.rms_norm")
    positions = weights["vision_tower.transformer.embeddings.position_embedding.weight"]
    if positions.shape != (length, width):
        raise ValueError("ovis2 learned positions disagree with the pixel grid")
    hidden = add(hidden, constant(positions[None]))
    depth = {
        int(k.split(".")[4])
        for k in weights
        if k.startswith("vision_tower.transformer.encoder.layers.")
    }
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("ovis2 encoder depth disagrees with its checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_tower.transformer.encoder.layers.{index}"
        source = rms(hidden, prefix + ".rms_norm1")
        q, k, v = [
            heads_layout(linear(source, prefix + f".attention.{name}_proj"), length)
            for name in ("q", "k", "v")
        ]
        hidden = add(hidden, linear(attention(q, k, v, length), prefix + ".attention.out_proj"))
        source = rms(hidden, prefix + ".rms_norm2")
        gate = linear(source, prefix + ".ffn.gate_proj")
        gate = multiply(
            gate, network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        )
        inner = multiply(gate, linear(source, prefix + ".ffn.up_proj"))
        hidden = add(hidden, linear(inner, prefix + ".ffn.down_proj"))
    hidden = rms(hidden, "vision_tower.transformer.rms_norm")
    stride = cfg["hidden_stride"]
    grid = size // patch
    merged_grid = grid // stride
    # Merge the 2x2 spatial neighbourhood before the visual-token classifier.
    hidden = shuffle(
        hidden, (1, merged_grid, stride, merged_grid, stride, width), (0, 1, 3, 2, 4, 5)
    )
    hidden = shuffle(hidden, (1, merged_grid * merged_grid, stride * stride * width))
    logits = linear(hidden, "vision_tower.head_linear")
    classes = cfg["vocab_size"] - cfg["num_visual_indicator_tokens"]
    if tuple(logits.shape) != (1, merged_grid * merged_grid, classes):
        raise ValueError("ovis2 visual-token classifier disagrees with its vocabulary")
    # The LayerNorm and the softmax over the visual vocabulary run in float32.
    norm = network.add_normalization_v2(
        cast(logits, trt.float32),
        constant(weights["vision_tower.head_norm.weight"].reshape(1, 1, classes), np.float32),
        constant(weights["vision_tower.head_norm.bias"].reshape(1, 1, classes), np.float32),
        1 << 2,
    )
    norm.epsilon = 1e-5
    probability = network.add_softmax(norm.get_output(0))
    probability.axes = 1 << 2
    table = weights["visual_embeddings_table.weight"]
    if table.shape != (cfg["vocab_size"], cfg["projection_dim"]):
        raise ValueError("ovis2 visual embedding table disagrees with its metadata")
    # Upstream pads the probability vector with zero indicator probabilities.
    # Multiplication by the non-indicator rows is exactly the same operation.
    embedding = network.add_matrix_multiply(
        cast(probability.get_output(0), work),
        trt.MatrixOperation.NONE,
        constant(table[:classes][None]),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    embedding = shuffle(
        cast(embedding, trt.float32),
        (1, merged_grid, merged_grid, cfg["projection_dim"]),
        (0, 3, 1, 2),
    )
    embedding.name = "image_features"
    network.mark_output(embedding)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("ovis2 engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("ovis2 supports image_to_spatial_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none"):
        raise NotImplementedError("ovis2 supports unquantized fp16 and fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("ovis2 supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ovis2 does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "ovis2 image features do not support language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("ovis2 image features use the checkpoint image resolution")
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix("model."): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith(("model.vision_tower.", "model.visual_embeddings_table."))
    }
    if not weights:
        raise ValueError("ovis2 checkpoint has no vision tower or visual embedding table")
    writer.set_header(family="ovis2", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json("runtime.json", runtime)
