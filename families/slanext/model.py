# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the two strongly typed SLANeXt engine sections (fp16 or FP32 encoder, FP32 decoder)."""

from pathlib import Path

from .config import (
    ATTENTION_CELL,
    GENERATOR,
    HIDDEN_SIZE,
    IMAGE_SIZE,
    VISION,
    VISION_TOWER,
    VOCAB_SIZE,
    check_config,
)


def checkpoint_shapes():
    hidden = VISION["hidden_size"]
    patch = VISION["patch_size"]
    grid = IMAGE_SIZE // patch
    neck = VISION["output_channels"]
    mlp = VISION["mlp_dim"]
    shapes = {
        VISION_TOWER + "pos_embed": (1, grid, grid, hidden),
        VISION_TOWER + "patch_embed.projection.weight": (hidden, 3, patch, patch),
        VISION_TOWER + "patch_embed.projection.bias": (hidden,),
        VISION_TOWER + "neck.conv1.weight": (neck, hidden, 1, 1),
        VISION_TOWER + "neck.conv2.weight": (neck, neck, 3, 3),
        "backbone.post_conv.weight": (HIDDEN_SIZE, neck, 3, 3),
        ATTENTION_CELL + ".input_to_hidden.weight": (HIDDEN_SIZE, HIDDEN_SIZE),
        ATTENTION_CELL + ".hidden_to_hidden.weight": (HIDDEN_SIZE, HIDDEN_SIZE),
        ATTENTION_CELL + ".hidden_to_hidden.bias": (HIDDEN_SIZE,),
        ATTENTION_CELL + ".score.weight": (1, HIDDEN_SIZE),
        ATTENTION_CELL + ".rnn.weight_ih": (3 * HIDDEN_SIZE, HIDDEN_SIZE + VOCAB_SIZE),
        ATTENTION_CELL + ".rnn.weight_hh": (3 * HIDDEN_SIZE, HIDDEN_SIZE),
        ATTENTION_CELL + ".rnn.bias_ih": (3 * HIDDEN_SIZE,),
        ATTENTION_CELL + ".rnn.bias_hh": (3 * HIDDEN_SIZE,),
        GENERATOR + ".fc1.weight": (HIDDEN_SIZE, HIDDEN_SIZE),
        GENERATOR + ".fc1.bias": (HIDDEN_SIZE,),
        GENERATOR + ".fc2.weight": (VOCAB_SIZE, HIDDEN_SIZE),
        GENERATOR + ".fc2.bias": (VOCAB_SIZE,),
    }
    for index in (1, 2):
        for parameter in ("weight", "bias"):
            shapes[f"{VISION_TOWER}neck.layer_norm{index}.{parameter}"] = (neck,)
    for index in range(VISION["num_hidden_layers"]):
        prefix = f"{VISION_TOWER}layers.{index}."
        for layer in ("layer_norm1", "layer_norm2"):
            for parameter in ("weight", "bias"):
                shapes[f"{prefix}{layer}.{parameter}"] = (hidden,)
        for layer, output, input_width in (
            ("attn.qkv", 3 * hidden, hidden),
            ("attn.proj", hidden, hidden),
            ("mlp.lin1", mlp, hidden),
            ("mlp.lin2", hidden, mlp),
        ):
            shapes[f"{prefix}{layer}.weight"] = (output, input_width)
            shapes[f"{prefix}{layer}.bias"] = (output,)
        extent = grid if index in VISION["global_attn_indexes"] else VISION["window_size"]
        for axis in ("h", "w"):
            shapes[f"{prefix}attn.rel_pos_{axis}"] = (
                2 * extent - 1,
                hidden // VISION["num_attention_heads"],
            )
    return shapes


def validate_shapes(shapes):
    expected = checkpoint_shapes()
    missing = sorted(expected.keys() - shapes.keys())
    extra = sorted(shapes.keys() - expected.keys())
    incompatible = sorted(
        name for name in shapes.keys() & expected.keys() if shapes[name] != expected[name]
    )
    if missing or extra or incompatible:
        raise ValueError(
            f"Invalid SLANeXt weights (missing={missing}, unexpected={extra}, "
            f"wrong shapes={incompatible})"
        )


def validate_checkpoint(checkpoint):
    slices = {name: checkpoint.get_slice(name) for name in checkpoint.keys()}
    validate_shapes({name: tuple(tensor.get_shape()) for name, tensor in slices.items()})
    for name, tensor in slices.items():
        dtype = tensor.get_dtype()
        if dtype not in {"F16", "F32"}:
            raise ValueError(f"Unsupported SLANeXt checkpoint dtype for {name}: {dtype}")


def build(request, writer):
    if (request.family, request.task, request.backend) != (
        "slanext",
        "images_text_to_text",
        "trt",
    ) or request.precision not in ("fp16", "fp32"):
        raise ValueError("SLANeXt requires the images_text_to_text Task and TensorRT fp16 or FP32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SLANeXt supports batch 1, TP1, and CP1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("slanext does not support dynamic_kv_cache")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise ValueError("SLANeXt FP8 quantizes the fp16 vision encoder; use --precision fp16")
    if (
        request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or any(
            value is not None
            for value in (
                request.max_sequence_length,
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.mtp_seq_len,
                request.graph_transform,
            )
        )
    ):
        raise ValueError("SLANeXt uses a fixed image and output profile, unquantized or fp8")
    directory = Path(request.model_dir)
    check_config(directory)

    import numpy as np
    from safetensors import safe_open

    from .decoder import build_decoder
    from .vision import build_encoder

    weights = {}
    with safe_open(directory / "model.safetensors", framework="np") as checkpoint:
        validate_checkpoint(checkpoint)
        for name in checkpoint.keys():
            widened = np.array(checkpoint.get_tensor(name), dtype=np.float32, order="C", copy=True)
            if not np.isfinite(widened).all():
                raise ValueError(f"Nonfinite SLANeXt checkpoint tensor: {name}")
            weights[name] = widened
    # fp16 applies to the vision encoder; the recurrent structure decoder stays FP32.
    # fp8: the encoder MLP projections are quantized from the original checkpoint while the
    # graph is built, with the stored activation scales. FP8 weights are never stored.
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights, VISION)
    encoder = build_encoder(
        weights, precision=request.precision, quant=quant, verbose=request.verbose
    )
    decoder = build_decoder(weights, verbose=request.verbose)
    writer.set_header(family="slanext", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", encoder)
    writer.add_bytes("decoder.plan", decoder)
