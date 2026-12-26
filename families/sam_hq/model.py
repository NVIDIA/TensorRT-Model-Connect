# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAM-HQ window/global image encoder, first HQ intermediate, and convolution neck.

Precision: fp16 (the default) runs the 12 vision blocks and the convolution neck in
float16; the patch embedding, the absolute positions, the layer-norm statistics and the
engine I/O stay float32 (an fp16 patch embedding moves the features about twice as far
from the reference). fp32 runs every layer in float32 with TF32 off.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from . import graph as g

_WORK_TYPES = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "sam_hq" or model.get("architectures") != ["SamHQModel"]:
        raise ValueError("sam_hq requires SamHQModel checkpoint metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("hidden_act") != "gelu"
        or cfg.get("num_channels") != 3
        or not all(cfg.get(k) for k in ("use_abs_pos", "use_rel_pos", "qkv_bias"))
    ):
        raise NotImplementedError(
            "sam_hq supports the RGB exact-GELU encoder with absolute and relative positions"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "image_size",
        "patch_size",
        "window_size",
        "mlp_dim",
        "output_channels",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"sam_hq requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or cfg["image_size"] % cfg["patch_size"]:
        raise ValueError("sam_hq attention heads and image patches disagree")
    globals = cfg.get("global_attn_indexes")
    if (
        not isinstance(globals, list)
        or not globals
        or globals != sorted(set(globals))
        or any(type(i) is not int or not 0 <= i < cfg["num_hidden_layers"] for i in globals)
    ):
        raise ValueError("sam_hq requires ordered global attention blocks")
    if not math.isfinite(cfg.get("layer_norm_eps", 0)) or cfg.get("layer_norm_eps", 0) <= 0:
        raise ValueError("sam_hq normalization epsilon must be positive and finite")
    size = cfg["image_size"]
    if (
        processor.get("size") != dict(longest_edge=size)
        or processor.get("pad_size") != dict(height=size, width=size)
        or processor.get("resample") != 2
        or processor.get("image_mean") != [0.485, 0.456, 0.406]
        or processor.get("image_std") != [0.229, 0.224, 0.225]
        or not all(
            processor.get(k, True)
            for k in ("do_resize", "do_pad", "do_rescale", "do_normalize", "do_convert_rgb")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("sam_hq requires its Pillow bilinear ImageNet processor")
    return dict(cfg), dict(
        input_image_h=size,
        input_image_w=size,
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
        outputs=[
            dict(
                name="image_embeddings", channels=cfg["output_channels"], stride=cfg["patch_size"]
            ),
            dict(name="early_features", channels=cfg["hidden_size"], stride=cfg["patch_size"]),
        ],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    if precision not in _WORK_TYPES:
        raise NotImplementedError(f"sam_hq builds fp16 or fp32, not {precision}")
    work, work_np = _WORK_TYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    width, heads, size, patch, window = (
        cfg[k]
        for k in ("hidden_size", "num_attention_heads", "image_size", "patch_size", "window_size")
    )
    grid, dim = size // patch, width // heads

    def constant(values, dtype=work_np):
        values = np.ascontiguousarray(values, dtype=dtype)
        return network.add_constant(values.shape, values).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(source, prefix):
        return g.add_linear(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], work_np
        )

    def norm(source, prefix, eps=None):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"] if eps is None else eps,
        )

    def attention(source, prefix, batch, side):
        qkv = weights[prefix + ".qkv.weight"]
        bias = weights[prefix + ".qkv.bias"]
        if qkv.shape != (3 * width, width) or bias.shape != (3 * width,):
            raise ValueError("sam_hq fused QKV projection disagrees with metadata")
        rows = side * side
        q, k, v = [
            shuffle(
                g.add_linear(
                    network,
                    source,
                    qkv[i * width : (i + 1) * width],
                    bias[i * width : (i + 1) * width],
                    work_np,
                ),
                (batch, rows, heads, dim),
                (0, 2, 1, 3),
            )
            for i in range(3)
        ]
        q, k, v = [shuffle(x, (batch * heads, rows, dim)) for x in (q, k, v)]
        scaled_q = multiply(q, constant(np.full((1, 1, 1), dim**-0.5)))
        scores = network.add_matrix_multiply(
            scaled_q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        relative = []
        indices = np.arange(side)[:, None] - np.arange(side)[None, :] + side - 1
        query_grid = shuffle(q, (batch * heads, side, side, dim))
        for axis in ("h", "w"):
            table = weights[prefix + ".rel_pos_" + axis]
            if table.shape != (2 * side - 1, dim):
                raise ValueError(
                    "sam_hq learned relative positions disagree with the attention grid"
                )
            positions = constant(table[indices][None])
            query = (
                query_grid
                if axis == "h"
                else shuffle(query_grid, (batch * heads, side, side, dim), (0, 2, 1, 3))
            )
            values = network.add_matrix_multiply(
                query, trt.MatrixOperation.NONE, positions, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            if axis == "w":
                values = shuffle(values, (batch * heads, side, side, side), (0, 2, 1, 3))
            target = (
                (batch * heads, side, side, side, 1)
                if axis == "h"
                else (batch * heads, side, side, 1, side)
            )
            relative.append(shuffle(values, target))
        # Add height and width contributions before adding them to QK, as in
        # the reference's decomposed relative-position expression.
        relative = g.add_sum(network, relative[0], relative[1])
        scores = g.add_sum(network, scores, shuffle(relative, (batch * heads, rows, rows)))
        probabilities = network.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (batch, heads, side, side, dim), (0, 2, 3, 1, 4))
        return linear(shuffle(context, (batch, side, side, width)), prefix + ".proj")

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    hidden = g.add_conv2d(
        network,
        pixels,
        weights["patch_embed.projection.weight"],
        weights["patch_embed.projection.bias"],
        stride=(patch, patch),
    )
    hidden = shuffle(hidden, (1, width, grid, grid), (0, 2, 3, 1))
    if weights["pos_embed"].shape != (1, grid, grid, width):
        raise ValueError("sam_hq absolute positions disagree with the image grid")
    hidden = g.add_sum(network, hidden, constant(weights["pos_embed"], np.float32))
    hidden = g.add_cast(network, hidden, work)
    layers = {int(k.split(".")[1]) for k in weights if k.startswith("layers.")}
    if layers != set(range(cfg["num_hidden_layers"])):
        raise ValueError("sam_hq checkpoint layer depth disagrees with metadata")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        if index in cfg["global_attn_indexes"]:
            projected = attention(source, prefix + ".attn", 1, grid)
        else:
            count = math.ceil(grid / window)
            padded_side = count * window
            pad = network.add_slice(
                source, (0, 0, 0, 0), (1, padded_side, padded_side, width), (1, 1, 1, 1)
            )
            pad.mode = trt.SampleMode.FILL
            pad.set_input(4, constant(np.asarray(0.0)))
            windowed = shuffle(
                pad.get_output(0), (1, count, window, count, window, width), (0, 1, 3, 2, 4, 5)
            )
            windowed = shuffle(windowed, (count * count, window, window, width))
            projected = attention(windowed, prefix + ".attn", count * count, window)
            projected = shuffle(
                projected, (1, count, count, window, window, width), (0, 1, 3, 2, 4, 5)
            )
            projected = shuffle(projected, (1, padded_side, padded_side, width))
            projected = network.add_slice(
                projected, (0, 0, 0, 0), (1, grid, grid, width), (1, 1, 1, 1)
            ).get_output(0)
        hidden = g.add_sum(network, hidden, projected)
        source = norm(hidden, prefix + ".layer_norm2")
        hidden = g.add_sum(
            network,
            hidden,
            linear(
                g.add_gelu(network, linear(source, prefix + ".mlp.lin1"), work_np),
                prefix + ".mlp.lin2",
            ),
        )
        if index == cfg["global_attn_indexes"][0]:
            early = g.add_cast(
                network, shuffle(hidden, (1, grid, grid, width), (0, 3, 1, 2)), trt.float32
            )
            early.name = "early_features"
            network.mark_output(early)
    hidden = shuffle(hidden, (1, grid, grid, width), (0, 3, 1, 2))
    channels = cfg["output_channels"]
    for index in (1, 2):
        weight = weights[f"neck.conv{index}.weight"]
        conv = network.add_convolution_nd(
            hidden,
            channels,
            tuple(weight.shape[-2:]),
            trt.Weights(np.ascontiguousarray(weight, dtype=work_np)),
            trt.Weights(),
        )
        if index == 2:
            conv.padding_nd = (1, 1)
        hidden = shuffle(conv.get_output(0), (1, channels, grid, grid), (0, 2, 3, 1))
        hidden = norm(hidden, f"neck.layer_norm{index}", 1e-6)
        hidden = shuffle(hidden, (1, grid, grid, channels), (0, 3, 1, 2))
    hidden = g.add_cast(network, hidden, trt.float32)
    hidden.name = "image_embeddings"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("sam_hq engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("sam_hq supports image_to_spatial_features on TensorRT")
    if request.precision not in _WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("sam_hq supports unquantized fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("sam_hq does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("sam_hq does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("sam_hq supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("sam_hq features have no language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        v is not None and v != cfg["image_size"]
        for v in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("sam_hq uses the checkpoint image resolution")
    from safetensors.torch import load_file

    prefix = "vision_encoder."
    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix(prefix): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith(prefix)
    }
    if not weights:
        raise ValueError("sam_hq checkpoint has no vision encoder weights")
    writer.set_header(family="sam_hq", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, verbose=request.verbose, precision=request.precision),
    )
    writer.add_json("runtime.json", runtime)
