# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLCD vision backbone with learned class angles and two-dimensional RoPE.

fp16 (the default) runs the projections, the rotary embedding, the attention and the GELU in
float16. The residual stream, the layer-norm statistics, the patch convolution and the class
embedding stay float32, and the engine input and output are float32 at every precision, so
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
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "mlcd" or cfg.get("architectures") != ["MLCDVisionModel"]:
        raise ValueError("mlcd requires MLCDVisionModel metadata")
    if (
        cfg.get("hidden_act") != "gelu"
        or cfg.get("num_channels", 3) != 3
        or cfg.get("num_key_value_groups", 1) != 1
    ):
        raise NotImplementedError("mlcd supports RGB, exact GELU, and equal query/key/value heads")
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "image_size",
        "patch_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"mlcd requires a positive integer {key}")
    if (
        cfg["hidden_size"] % (4 * cfg["num_attention_heads"])
        or cfg["image_size"] % cfg["patch_size"]
    ):
        raise ValueError("mlcd requires complete patches and four rotary quadrants per head")
    if not math.isfinite(cfg["layer_norm_eps"]) or cfg["layer_norm_eps"] <= 0:
        raise ValueError("mlcd layer norm epsilon must be positive and finite")
    size = cfg["image_size"]
    edge = processor.get("size", {}).get("shortest_edge", 0)
    if (
        processor.get("crop_size") != {"height": size, "width": size}
        or type(edge) is not int
        or edge < size
    ):
        raise NotImplementedError("mlcd requires the checkpoint center crop")
    if (
        processor.get("resample", 3) != 3
        or not all(
            processor.get(key, True)
            for key in (
                "do_resize",
                "do_center_crop",
                "do_convert_rgb",
                "do_normalize",
                "do_rescale",
            )
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "mlcd requires bicubic RGB resize, center crop, and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("mlcd requires finite RGB means and positive deviations")
    return cfg, {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": edge,
        "resample": 3,
        "image_mean": mean,
        "image_std": std,
        "hidden_size": cfg["hidden_size"],
    }


def rotary_angles(grid, head_dim, class_angles):
    dimension = head_dim // 2
    inverse = np.float32(1) / np.power(
        np.float32(10000), np.arange(0, dimension, 2, dtype=np.float32) / dimension
    )
    frequencies = np.arange(grid, dtype=np.float32)[:, None] * inverse[None]
    rows, columns = np.indices((grid, grid))
    spatial = np.concatenate((frequencies[rows.ravel()], frequencies[columns.ravel()]), axis=1)
    angles = np.concatenate(
        (np.asarray(class_angles, dtype=np.float32).reshape(1, dimension), spatial), axis=0
    )
    return np.ascontiguousarray(np.concatenate((angles, angles), axis=1))


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    """Serialize the engine; ``quant`` (an ``MlcdQuantContext``) makes its projections FP8."""
    if precision not in PRECISIONS:
        raise ValueError(f"mlcd builds {' or '.join(PRECISIONS)}, got {precision!r}")
    with g.constant_buffers():
        return _build_engine(weights, cfg, verbose=verbose, precision=precision, quant=quant)


def _build_engine(weights, cfg, *, verbose, precision, quant):
    work, work_np = (trt.float16, np.float16) if precision == "fp16" else (trt.float32, np.float32)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width, heads, size, patch = (
        cfg[key] for key in ("hidden_size", "num_attention_heads", "image_size", "patch_size")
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
        weight = weights[prefix + ".weight"]
        matmul = None if quant is None else quant.matmul(prefix, weight)
        return g.add_linear(
            network, source, weight, weights[prefix + ".bias"], work_np, matmul=matmul
        )

    def cast(source, dtype):
        return source if source.dtype == dtype else network.add_cast(source, dtype).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    angles = rotary_angles(grid, head_dim, weights["vision_model.class_pos_emb"])
    cosine = g.add_constant(network, (1, length, 1, head_dim), np.cos(angles), work_np)
    sine = g.add_constant(network, (1, length, 1, head_dim), np.sin(angles), work_np)
    scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5), work_np)

    def rope(source):
        first = network.add_slice(
            source, (0, 0, 0, 0), (1, length, heads, head_dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        last = network.add_slice(
            source, (0, 0, 0, head_dim // 2), (1, length, heads, head_dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        negative = network.add_unary(last, trt.UnaryOperation.NEG).get_output(0)
        rotated = network.add_concatenation([negative, first])
        rotated.axis = 3
        return g.add_sum(network, multiply(source, cosine), multiply(rotated.get_output(0), sine))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    patch_weights = np.ascontiguousarray(weights["vision_model.embeddings.patch_embedding.weight"])
    if patch_weights.shape != (width, 3, patch, patch):
        raise ValueError("mlcd patch weights disagree with its metadata")
    embedded = network.add_convolution_nd(
        pixels, width, (patch, patch), trt.Weights(patch_weights), trt.Weights()
    )
    embedded.stride_nd = (patch, patch)
    tokens = shuffle(embedded.get_output(0), (1, width, grid * grid), (0, 2, 1))
    cls = g.add_constant(network, (1, 1, width), weights["vision_model.embeddings.class_embedding"])
    combined = network.add_concatenation([cls, tokens])
    combined.axis = 1
    # The residual stream stays float32; the branches of the blocks run in the work precision.
    hidden = norm(combined.get_output(0), "vision_model.pre_layrnorm")
    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("mlcd layer count disagrees with its checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = cast(norm(hidden, prefix + ".layer_norm1"), work)
        projections = []
        for name in ("q", "k", "v"):
            projected = shuffle(
                linear(source, prefix + f".self_attn.{name}_proj"), (1, length, heads, head_dim)
            )
            if name != "v":
                projected = rope(projected)
            projections.append(shuffle(projected, (1, length, heads, head_dim), (0, 2, 1, 3)))
        q, k, v = projections
        # Scale the query before the product so large scores cannot overflow float16.
        scores = network.add_matrix_multiply(
            multiply(q, scale), trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        attention = linear(shuffle(context, (1, length, width)), prefix + ".self_attn.out_proj")
        hidden = g.add_sum(network, hidden, cast(attention, trt.float32))
        inner = linear(cast(norm(hidden, prefix + ".layer_norm2"), work), prefix + ".mlp.fc1")
        inner = linear(g.add_gelu(network, inner, work_np), prefix + ".mlp.fc2")
        hidden = g.add_sum(network, hidden, cast(inner, trt.float32))
    cls = network.add_slice(hidden, (0, 0, 0), (1, 1, width), (1, 1, 1)).get_output(0)
    pooled = norm(shuffle(cls, (1, width)), "vision_model.post_layernorm")
    pooled.name = "pooled_features"
    network.mark_output(pooled)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("mlcd engine build failed")
    return bytes(plan)


def load_weights(root):
    from safetensors.numpy import load_file

    root = Path(root)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        return load_file(str(root / "model.safetensors"))
    mapping = json.loads(index_path.read_text())["weight_map"]
    if not mapping or any(
        not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
        for name in mapping.values()
    ):
        raise ValueError("mlcd weight index must reference local safetensors basenames")
    weights = {}
    for name in sorted(set(mapping.values())):
        shard = load_file(str(root / name))
        if set(weights).intersection(shard):
            raise ValueError("mlcd weight shards contain duplicate tensor names")
        if any(mapping.get(key) != name for key in shard):
            raise ValueError("mlcd shard contents disagree with weight index")
        weights.update(shard)
    if set(weights) != set(mapping):
        raise ValueError("mlcd checkpoint is missing indexed tensors")
    return weights


def build(request, writer):
    if request.task != "image_to_pooled_features" or request.backend != "trt":
        raise ValueError("mlcd supports image_to_pooled_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("mlcd supports fp16 and fp32, and fp8 quantization with fp16")
    if request.quantization == "fp8" and request.precision != "fp16":
        # The FP8 scales and the measurements are for the fp16 graph.
        raise ValueError(f"mlcd fp8 builds fp16 only; got precision {request.precision}")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("mlcd supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mlcd does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("mlcd does not support language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        v is not None and v != cfg["image_size"]
        for v in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("mlcd uses the checkpoint image resolution")
    weights = load_weights(request.model_dir)
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context, scale_key

        key = scale_key(cfg)
        quant = make_quant_context(weights, key, cfg["num_hidden_layers"], "fp8")
    writer.set_header(family="mlcd", task=request.task, backend=request.backend)
    plan = build_engine(
        weights, cfg, verbose=request.verbose, precision=request.precision, quant=quant
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
