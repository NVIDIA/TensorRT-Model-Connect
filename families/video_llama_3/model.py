# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VideoLLaMA3 image vision transformer and complete multimodal projector.

fp16 (the default) runs the projections, the rotary positions, the attention, the encoder MLPs
and the projector in float16. The residual stream, the LayerNorm statistics and the patch
convolution stay float32, and the engine input and output are float32 at every precision, so
the runtime is the same. fp32 keeps the float32 engine with TF32 off.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from . import graph as g

PRECISIONS = ("fp16", "fp32")


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "video_llama_3" or model.get("architectures") != [
        "VideoLlama3ForConditionalGeneration"
    ]:
        raise ValueError("video_llama_3 requires VideoLlama3ForConditionalGeneration metadata")
    cfg = model["vision_config"]
    if cfg.get("hidden_act") != "gelu_pytorch_tanh" or cfg.get("num_channels") != 3:
        raise NotImplementedError("video_llama_3 supports the RGB tanh-GELU vision tower")
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "patch_size",
        "intermediate_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"video_llama_3 requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or (cfg["hidden_size"] // cfg["num_attention_heads"]) % 4
        or 224 % cfg["patch_size"]
    ):
        raise ValueError("video_llama_3 rotary axes, heads, and image patches disagree")
    if not math.isfinite(cfg.get("layer_norm_eps", 0)) or cfg.get("layer_norm_eps", 0) <= 0:
        raise ValueError("video_llama_3 requires a positive finite normalization epsilon")
    if (
        processor.get("resample") != 3
        or processor.get("patch_size") != cfg["patch_size"]
        or processor.get("temporal_patch_size") != 1
        or processor.get("merge_size") != 1
        or processor.get("size") != dict(shortest_edge=3136, longest_edge=3211264)
        or processor.get("image_mean") != [0.5] * 3
        or processor.get("image_std") != [0.5] * 3
        or not all(
            processor.get(k, True)
            for k in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "video_llama_3 requires the checkpoint's RGB single-image processor"
        )
    projection = model["text_config"]["hidden_size"]
    if type(projection) is not int or projection < 1:
        raise ValueError("video_llama_3 projection dimension must be positive")
    return dict(cfg, image_size=224, projection_dim=projection), dict(
        input_image_h=224,
        input_image_w=224,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        outputs=[dict(name="image_features", channels=projection, stride=cfg["patch_size"])],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    """Serialize the engine in ``precision`` (fp16 or fp32)."""
    if precision not in PRECISIONS:
        raise ValueError(f"video_llama_3 builds {' or '.join(PRECISIONS)}, got {precision!r}")
    # TensorRT keeps only a pointer to constant data until the engine is built, and a float16
    # copy of a float32 checkpoint tensor has no other owner: hold every buffer here.
    buffers = []
    plan = _build_engine(weights, cfg, buffers, verbose=verbose, precision=precision)
    buffers.clear()
    return plan


def _build_engine(weights, cfg, buffers, *, verbose, precision):
    half = precision == "fp16"
    work, work_np = (trt.float16, np.float16) if half else (trt.float32, np.float32)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    # Higher optimization selected tactics that exceed the FP32 feature tolerance. The fp16
    # engine is gated by cosine and relative error and uses the default level.
    settings.builder_optimization_level = 3 if half else 0
    settings.clear_flag(trt.BuilderFlag.TF32)
    width, heads, patch = (cfg[k] for k in ("hidden_size", "num_attention_heads", "patch_size"))
    size = 224
    grid, head_dim = size // patch, width // heads
    length = grid * grid

    def held(values):
        values = np.ascontiguousarray(np.asarray(values, dtype=work_np))
        buffers.append(values)
        return values

    def cast(source, dtype):
        return source if source.dtype == dtype else network.add_cast(source, dtype).get_output(0)

    def norm(source, prefix):
        """LayerNorm of the float32 residual stream, computed in float32."""
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix):
        weight, bias = weights[prefix + ".weight"], weights[prefix + ".bias"]
        if half:
            weight, bias = held(weight), held(bias)
        return g.add_linear(network, source, weight, bias, work_np)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = weights["vision_model.embeddings.patch_embedding.weight"]
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("video_llama_3 patch weights disagree with checkpoint metadata")
    embedded = g.add_conv2d(
        network,
        pixels,
        kernel,
        weights["vision_model.embeddings.patch_embedding.bias"],
        stride=(patch, patch),
    )
    hidden = shuffle(embedded, (1, width, length), (0, 2, 1))
    # Two-dimensional rotary positions, with merge_size=1 and one image.
    # The row and column angles fill consecutive halves of the rotary cache.
    import torch

    inverse = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float32) / (head_dim // 2))
    )
    h = torch.arange(grid).view(grid, 1).expand(grid, grid).flatten()
    w = torch.arange(grid).view(1, grid).expand(grid, grid).flatten()
    positions = torch.stack((h, w), dim=-1)
    angles = torch.outer(torch.arange(grid, dtype=torch.float32), inverse)[positions].flatten(1)
    # TensorRT's split-half rotation shares the cache across both halves of the head.
    rotary_shape = (1, length, head_dim // 2)
    cosine_values = held(angles.cos().numpy())
    sine_values = held(angles.sin().numpy())
    cosine = g.add_constant(network, rotary_shape, cosine_values, dtype=work_np)
    sine = g.add_constant(network, rotary_shape, sine_values, dtype=work_np)

    def rotate(source):
        source = shuffle(source, (1, length, heads, head_dim), (0, 2, 1, 3))
        return network.add_rotary_embedding(
            source, cosine, sine, interleaved=False, rotary_embedding_dim=head_dim
        ).get_output(0)

    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("video_llama_3 encoder depth disagrees with checkpoint")
    # The residual stream stays float32; the branches of the blocks run in the work precision.
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = cast(norm(hidden, prefix + ".layer_norm1"), work)
        q, k = [rotate(linear(source, prefix + f".self_attn.{name}_proj")) for name in ("q", "k")]
        v = shuffle(
            linear(source, prefix + ".self_attn.v_proj"), (1, length, heads, head_dim), (0, 2, 1, 3)
        )
        if half:
            # Scale the query before the product so the scores stay in the float16 range.
            scale = g.add_constant(network, (1, 1, 1, 1), held([head_dim**-0.5]), dtype=work_np)
            q = network.add_elementwise(q, scale, trt.ElementWiseOperation.PROD).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if not half:
            scores = network.add_elementwise(
                scores,
                g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)),
                trt.ElementWiseOperation.PROD,
            ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        if half:
            context = network.add_matrix_multiply(
                probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
            ).get_output(0)
        else:
            # Restore the value mean after the weighted sum, since probabilities sum to one.
            value_mean = network.add_reduce(v, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
            centered_values = network.add_elementwise(
                v, value_mean, trt.ElementWiseOperation.SUB
            ).get_output(0)
            context = network.add_matrix_multiply(
                probability.get_output(0),
                trt.MatrixOperation.NONE,
                centered_values,
                trt.MatrixOperation.NONE,
            ).get_output(0)
            context = network.add_elementwise(
                context, value_mean, trt.ElementWiseOperation.SUM
            ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        attended = linear(shuffle(context, (1, length, width)), prefix + ".self_attn.out_proj")
        hidden = g.add_sum(network, hidden, cast(attended, trt.float32))
        inner = linear(cast(norm(hidden, prefix + ".layer_norm2"), work), prefix + ".mlp.fc1")
        if inner.shape[-1] != cfg["intermediate_size"]:
            raise ValueError("video_llama_3 MLP expansion disagrees with metadata")
        activated = network.add_activation(inner, trt.ActivationType.GELU_TANH).get_output(0)
        output = linear(activated, prefix + ".mlp.fc2")
        hidden = g.add_sum(network, hidden, cast(output, trt.float32))
    hidden = cast(norm(hidden, "vision_model.post_layernorm"), work)
    # merge_size=1 makes the upstream bilinear pixel-unshuffle identity.
    hidden = linear(
        g.add_gelu(network, linear(hidden, "projector.readout.0"), dtype=work_np),
        "projector.readout.2",
    )
    hidden = cast(hidden, trt.float32)
    if tuple(hidden.shape) != (1, length, cfg["projection_dim"]):
        raise ValueError("video_llama_3 projector disagrees with the language width")
    output = shuffle(hidden, (1, grid, grid, cfg["projection_dim"]), (0, 3, 1, 2))
    output.name = "image_features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("video_llama_3 engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("video_llama_3 supports image_to_spatial_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none"):
        raise NotImplementedError("video_llama_3 supports unquantized fp16 and fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("video_llama_3 supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("video_llama_3 does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "video_llama_3 image features do not support language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError(
            "video_llama_3 image features use the checkpoint image resolution"
        )
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix("model."): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith(("model.vision_model.", "model.projector."))
    }
    if not weights:
        raise ValueError("video_llama_3 checkpoint has no vision or projector weights")
    writer.set_header(family="video_llama_3", task=request.task, backend=request.backend)
    plan = build_engine(weights, cfg, verbose=request.verbose, precision=request.precision)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
