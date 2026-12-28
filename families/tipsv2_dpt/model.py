# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TIPSv2 DPT checkpoint's full vision backbone and its four normalized feature taps.

The engine reads float32 pixels and writes float32 feature maps at every precision. An fp16
engine (the default) runs the patch convolution, all 12 blocks and the tap normalization in fp16,
with one fused fp16 attention kernel per block; the largest residual value measured on COCO
images is about 3e2, far inside the fp16 range. Only the exact GELU runs in fp32 between its two
casts: on B300 that engine is faster than one with an fp16 GELU (0.61 against 0.72 ms), on B200
the two are within 3%, and the error against the reference is no larger.
``precision="fp32"`` builds the float32 engine.
"""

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
    if model.get("model_type") != "tipsv2_dpt" or model.get("architectures") != ["TIPSv2DPTModel"]:
        raise ValueError("tipsv2_dpt requires TIPSv2DPTModel metadata")
    cfg = model["backbone_config"]
    if (
        cfg.get("model_type") != "tipsv2_vision_model"
        or cfg.get("hidden_act") != "gelu"
        or cfg.get("use_swiglu_ffn", False)
        or not cfg.get("qkv_bias")
        or not cfg.get("apply_layernorm")
        or cfg.get("num_channels") != 3
        or cfg.get("num_register_tokens") != 1
        or cfg.get("image_size") != 448
        or cfg.get("patch_size") != 14
    ):
        raise NotImplementedError(
            "tipsv2_dpt supports the checkpoint RGB GELU backbone with one register token"
        )
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers", "mlp_ratio"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"tipsv2_dpt requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("tipsv2_dpt attention heads disagree with hidden size")
    taps = cfg.get("out_indices")
    if (
        not isinstance(taps, list)
        or len(taps) != 4
        or taps != sorted(set(taps))
        or any(type(i) is not int or not 1 <= i <= cfg["num_hidden_layers"] for i in taps)
    ):
        raise ValueError("tipsv2_dpt requires four ordered vision output stages")
    if not math.isfinite(cfg.get("layer_norm_eps", 0)) or cfg.get("layer_norm_eps", 0) <= 0:
        raise ValueError("tipsv2_dpt normalization epsilon must be positive and finite")
    if (
        processor.get("size") != dict(height=448, width=448)
        or processor.get("resample") != 2
        or processor.get("do_normalize")
        or not processor.get("do_rescale")
        or not processor.get("do_resize")
        or not processor.get("do_convert_rgb")
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("tipsv2_dpt requires its unnormalized [0,1] RGB image contract")
    return dict(cfg), dict(
        input_image_h=448,
        input_image_w=448,
        image_mean=[0.0] * 3,
        image_std=[1.0] * 3,
        outputs=[
            dict(name=f"stage{i}", channels=cfg["hidden_size"], stride=cfg["patch_size"])
            for i in taps
        ],
    )


PRECISIONS = {"fp16": np.float16, "fp32": np.float32}


def build_engine(weights, cfg, dtype=np.float16, *, verbose=False):
    """Serialized engine computing in ``dtype`` (fp16 or fp32) with fp32 input and outputs."""
    dtype = np.dtype(dtype).type
    if dtype not in (np.float16, np.float32):
        raise NotImplementedError("tipsv2_dpt builds fp16 or fp32 engines")
    work = trt.float16 if dtype is np.float16 else trt.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    size, patch, width, heads = (
        cfg[k] for k in ("image_size", "patch_size", "hidden_size", "num_attention_heads")
    )
    grid, dim = size // patch, width // heads
    length = grid * grid + 2

    def constant(values):
        values = np.ascontiguousarray(values, dtype=dtype)
        return network.add_constant(values.shape, values).get_output(0)

    def cast(source, target):
        if source.dtype == target:
            return source
        return network.add_cast(source, target).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(source, prefix):
        return g.add_linear(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], dtype
        )

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    embedded = g.add_conv2d(
        network,
        cast(pixels, work),
        weights["patch_embed.proj.weight"],
        weights["patch_embed.proj.bias"],
        stride=(patch, patch),
        dtype=dtype,
    )
    patches = shuffle(embedded, (1, width, grid * grid), (0, 2, 1))
    positions = weights["pos_embed"]
    if positions.shape != (1, grid * grid + 1, width) or weights["register_tokens"].shape != (
        1,
        1,
        width,
    ):
        raise ValueError("tipsv2_dpt positions and register disagree with the checkpoint grid")
    cls = weights["cls_token"] + positions[:, :1]
    patches = g.add_sum(network, patches, constant(positions[:, 1:]))
    joined = network.add_concatenation(
        [constant(cls), constant(weights["register_tokens"]), patches]
    )
    joined.axis = 1
    hidden = joined.get_output(0)
    found = {int(k.split(".")[1]) for k in weights if k.startswith("blocks.")}
    if found != set(range(cfg["num_hidden_layers"])):
        raise ValueError("tipsv2_dpt checkpoint encoder depth disagrees with metadata")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"blocks.{index}"
        source = norm(hidden, prefix + ".norm1")
        qkv, bias = weights[prefix + ".attn.qkv.weight"], weights[prefix + ".attn.qkv.bias"]
        if qkv.shape != (3 * width, width) or bias.shape != (3 * width,):
            raise ValueError("tipsv2_dpt fused QKV projection disagrees with metadata")
        q, k, v = [
            shuffle(
                g.add_linear(
                    network,
                    source,
                    qkv[i * width : (i + 1) * width],
                    bias[i * width : (i + 1) * width],
                    dtype,
                ),
                (1, length, heads, dim),
                (0, 2, 1, 3),
            )
            for i in range(3)
        ]
        q = multiply(q, constant(np.full((1, 1, 1, 1), dim**-0.5)))
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, length, dim), (0, 2, 1, 3))
        projected = linear(shuffle(context, (1, length, width)), prefix + ".attn.proj")
        hidden = g.add_sum(
            network,
            hidden,
            multiply(projected, constant(weights[prefix + ".ls1.gamma"].reshape(1, 1, width))),
        )
        expanded = cast(linear(norm(hidden, prefix + ".norm2"), prefix + ".mlp.fc1"), trt.float32)
        source = linear(cast(g.add_gelu(network, expanded), work), prefix + ".mlp.fc2")
        hidden = g.add_sum(
            network,
            hidden,
            multiply(source, constant(weights[prefix + ".ls2.gamma"].reshape(1, 1, width))),
        )
        if index + 1 in cfg["out_indices"]:
            tapped = norm(hidden, "norm")
            patches = network.add_slice(
                tapped, (0, 2, 0), (1, grid * grid, width), (1, 1, 1)
            ).get_output(0)
            output = cast(shuffle(patches, (1, grid, grid, width), (0, 3, 1, 2)), trt.float32)
            output.name = f"stage{index + 1}"
            network.mark_output(output)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("tipsv2_dpt engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("tipsv2_dpt supports image_to_spatial_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none"):
        raise NotImplementedError("tipsv2_dpt supports unquantized fp16 and fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("tipsv2_dpt does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("tipsv2_dpt supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("tipsv2_dpt features have no language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        v is not None and v != cfg["image_size"]
        for v in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("tipsv2_dpt uses the checkpoint image resolution")
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix("vision_encoder."): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith("vision_encoder.")
    }
    if not weights:
        raise ValueError("tipsv2_dpt checkpoint has no vision encoder weights")
    writer.set_header(family="tipsv2_dpt", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, PRECISIONS[request.precision], verbose=request.verbose),
    )
    writer.add_json("runtime.json", runtime)
