# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VIP-LLaVA CLIP feature taps and complete normalized multimodal projector."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from . import graph as g
from .quantization import fp8_quantization


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "vipllava" or model.get("architectures") != [
        "VipLlavaForConditionalGeneration"
    ]:
        raise ValueError("vipllava requires VipLlavaForConditionalGeneration metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("model_type") != "clip_vision_model"
        or cfg.get("hidden_act", "quick_gelu") != "quick_gelu"
        or cfg.get("num_channels", 3) != 3
        or model.get("projector_hidden_act", "gelu") != "gelu"
    ):
        raise NotImplementedError(
            "vipllava supports the RGB QuickGELU CLIP tower and exact-GELU projector"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "image_size",
        "patch_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"vipllava requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or cfg["image_size"] % cfg["patch_size"]:
        raise ValueError("vipllava heads and patch grid disagree")
    tap_layers = model.get("vision_feature_layers", [-2, -5, -8, -11, 6])
    if (
        not isinstance(tap_layers, list)
        or not tap_layers
        or any(type(i) is not int for i in tap_layers)
    ):
        raise ValueError("vipllava requires an ordered list of feature taps")
    states = [i if i >= 0 else cfg["num_hidden_layers"] + 1 + i for i in tap_layers]
    if len(set(states)) != len(states) or any(
        not 1 <= i <= cfg["num_hidden_layers"] for i in states
    ):
        raise ValueError("vipllava taps exceed the vision encoder or repeat a state")
    projection = model["text_config"].get("hidden_size", 4096)
    if type(projection) is not int or projection < 1:
        raise ValueError("vipllava language projection width must be positive")
    eps, projector_eps = cfg.get("layer_norm_eps", 1e-5), model.get("projector_layernorm_eps", 1e-5)
    if any(not math.isfinite(e) or e <= 0 for e in (eps, projector_eps)):
        raise ValueError("vipllava normalization epsilons must be positive and finite")
    size = cfg["image_size"]
    if (
        processor.get("size") != dict(shortest_edge=size)
        or processor.get("crop_size") != dict(height=size, width=size)
        or processor.get("resample") != 3
        or not all(
            processor.get(k, True)
            for k in ("do_resize", "do_center_crop", "do_rescale", "do_normalize", "do_convert_rgb")
        )
        or processor.get("image_mean") != [0.48145466, 0.4578275, 0.40821073]
        or processor.get("image_std") != [0.26862954, 0.26130258, 0.27577711]
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("vipllava requires the checkpoint CLIP image processor")
    return dict(
        cfg,
        layer_norm_eps=eps,
        projector_layernorm_eps=projector_eps,
        tap_states=states,
        projection_dim=projection,
    ), dict(
        input_image_h=size,
        input_image_w=size,
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
        outputs=[dict(name="image_features", channels=projection, stride=cfg["patch_size"])],
    )


PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


def build_engine(weights, cfg, *, verbose=False, dtype=trt.float32, quant=None):
    """The image-feature plan with ``dtype`` matrix products.

    The projections and the two attention products run in ``dtype`` (fp32
    accumulation). Everything else stays fp32 in every precision: pixels,
    patch convolution, embeddings, the residual stream, layer norms, attention
    scaling and softmax, QuickGELU, the exact GELU and the features. With an
    fp16 residual stream the features drift twice as far from the fp32 model.
    ``quant`` (``quantization.QuantContext``) makes the projections it lists FP8.
    """
    stream, attention = trt.float32, dtype
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(settings)
    width, heads, size, patch = (
        cfg[k] for k in ("hidden_size", "num_attention_heads", "image_size", "patch_size")
    )
    grid, head_dim = size // patch, width // heads
    length = grid * grid + 1

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix):
        matmul = quant.matmul(prefix) if quant is not None else None
        output = g.add_linear(
            network,
            g.add_cast(network, source, dtype),
            None if matmul else weights[prefix + ".weight"],
            weights.get(prefix + ".bias"),
            dtype=dtype,
            matmul=matmul,
        )
        return g.add_cast(network, output, stream)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def scalar(value, kind):
        return g.add_constant(network, (1,) * 3, np.asarray(value), kind)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = np.ascontiguousarray(weights["vision_model.embeddings.patch_embedding.weight"])
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("vipllava patch weights disagree with checkpoint metadata")
    embedded = network.add_convolution_nd(
        pixels, width, (patch, patch), trt.Weights(kernel), trt.Weights()
    )
    embedded.stride_nd = (patch, patch)
    tokens = shuffle(embedded.get_output(0), (1, width, grid * grid), (0, 2, 1))
    cls = g.add_constant(network, (1, 1, width), weights["vision_model.embeddings.class_embedding"])
    combined = network.add_concatenation([cls, tokens])
    combined.axis = 1
    positions = weights["vision_model.embeddings.position_embedding.weight"]
    if positions.shape != (length, width):
        raise ValueError("vipllava learned positions disagree with the image grid")
    hidden = g.add_sum(
        network, combined.get_output(0), g.add_constant(network, (1, length, width), positions)
    )
    hidden = g.add_cast(network, norm(hidden, "vision_model.pre_layrnorm"), stream)
    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("vipllava encoder depth disagrees with checkpoint")
    taps = {}
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        q, k, v = [
            shuffle(
                g.add_cast(network, linear(source, prefix + f".self_attn.{name}_proj"), attention),
                (1, length, heads, head_dim),
                (0, 2, 1, 3),
            )
            for name in ("q", "k", "v")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(
            g.add_cast(network, scores, trt.float32),
            g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)),
        )
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            g.add_cast(network, probability.get_output(0), attention),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        hidden = g.add_sum(
            network,
            hidden,
            linear(shuffle(context, (1, length, width)), prefix + ".self_attn.out_proj"),
        )
        inner = linear(norm(hidden, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        scaled = multiply(inner, scalar(1.702, stream))
        gate = network.add_activation(scaled, trt.ActivationType.SIGMOID).get_output(0)
        hidden = g.add_sum(network, hidden, linear(multiply(inner, gate), prefix + ".mlp.fc2"))
        if index + 1 in cfg["tap_states"]:
            taps[index + 1] = network.add_slice(
                hidden, (0, 1, 0), (1, grid * grid, width), (1, 1, 1)
            ).get_output(0)
    joined = network.add_concatenation([taps[state] for state in cfg["tap_states"]])
    joined.axis = 2
    combined = joined.get_output(0)
    projector = "multi_modal_projector"
    combined = g.add_layer_norm(
        network,
        combined,
        weights[projector + ".projector_layernorm.weight"],
        weights[projector + ".projector_layernorm.bias"],
        cfg["projector_layernorm_eps"],
    )
    combined = linear(
        g.add_gelu(network, linear(combined, projector + ".linear_1")), projector + ".linear_2"
    )
    if tuple(combined.shape) != (1, grid * grid, cfg["projection_dim"]):
        raise ValueError("vipllava projector disagrees with its language width")
    output = shuffle(
        g.add_cast(network, combined, trt.float32),
        (1, grid, grid, cfg["projection_dim"]),
        (0, 3, 1, 2),
    )
    output.name = "image_features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("vipllava engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("vipllava supports image_to_spatial_features on TensorRT")
    if request.precision not in PRECISIONS:
        raise NotImplementedError("vipllava supports fp32, fp16 and bf16")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError("vipllava quantization must be none or fp8")
    if quantization == "fp8" and request.precision not in ("fp16", "bf16"):
        raise NotImplementedError("vipllava fp8 builds need fp16 or bf16 precision")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("vipllava supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("vipllava does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "vipllava image features do not support language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("vipllava image features use the checkpoint image resolution")
    from safetensors import safe_open

    index = json.loads((Path(request.model_dir) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    selected = {
        name: shard
        for name, shard in index.items()
        if name.startswith(("vision_tower.", "multi_modal_projector."))
    }
    if not selected:
        raise ValueError("vipllava checkpoint has no image tower or projector")
    weights = {}
    for shard in sorted(set(selected.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("vipllava weight index has an invalid shard filename")
        with safe_open(
            str(Path(request.model_dir) / shard), framework="pt", device="cpu"
        ) as stream:
            for name, owner in selected.items():
                if owner == shard:
                    weights[name.removeprefix("vision_tower.")] = (
                        stream.get_tensor(name).float().numpy()
                    )
    quant = None
    if quantization == "fp8":
        if any(name.endswith(("_scale", ".scales")) for name in index):
            raise ValueError("vipllava quantizes the original checkpoint; it is already quantized")
        quant = fp8_quantization(cfg, weights)
    writer.set_header(family="vipllava", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights,
            cfg,
            verbose=request.verbose,
            dtype=PRECISIONS[request.precision],
            quant=quant,
        ),
    )
    writer.add_json("runtime.json", runtime)
