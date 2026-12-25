# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V-JEPA2 video patch embedding, axial rotary attention and encoder features.

Precision: fp16 (the default) runs the projections and GELU in fp16, with the patch
embedding, the rotary embedding, the layer norms, a fused attention and the residual stream
in FP32.
``--precision fp32`` builds the FP32 network of the family-owned FP32 kernels (TF32 off).
Pixels in and features out are FP32 in both precisions.
"""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

_WORK_TYPES = {"fp16": trt.float16, "fp32": trt.float32}


def _rotary_tables(length, dim, grid):
    """Per-position cos and signed sin rows of the axial rotary embedding.

    Columns follow the family's FP32 rotary kernel: three axes (frame, row, column)
    of ``2 * ((dim // 3) // 2)`` columns each rotate adjacent pairs, and the last
    columns pass through. The sin row carries the pair sign, so the rotation is
    ``x * cos + swap_pairs(x) * sin``.
    """
    rotary = 2 * ((dim // 3) // 2)
    token = np.arange(length)
    positions = (token // (grid * grid), token // grid % grid, token % grid)
    cos = np.ones((length, dim), np.float32)
    sin = np.zeros((length, dim), np.float32)
    local = np.arange(rotary)
    omega = 1.0 / 10000.0 ** ((local % (rotary // 2)).astype(np.float64) / (rotary // 2))
    sign = np.where(local % 2 == 0, -1.0, 1.0)
    for axis, position in enumerate(positions):
        angle = position[:, None].astype(np.float64) * omega[None, :]
        columns = slice(axis * rotary, (axis + 1) * rotary)
        cos[:, columns] = np.cos(angle)
        sin[:, columns] = np.sin(angle) * sign
    return cos.reshape(1, 1, length, dim), sin.reshape(1, 1, length, dim)


def _encode_16bit(net, hidden, weights, cfg, work, length, grid):
    """Encoder layers with 16-bit GEMMs, fused FP32 attention and an FP32 residual stream.

    Layer norms, the rotary embedding, the attention and the residual sums stay in
    FP32; the projections and GELU run in ``work``. The query, key and value
    projections are one GEMM. The score scale ``head_dim ** -0.5`` is folded into
    the query projection, where it is a power of two for the checkpoint's 64-wide
    heads.
    """
    import torch

    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    dim = width // heads
    torch_type = torch.bfloat16 if work == trt.bfloat16 else torch.float16
    retained = []

    def constant(value, dtype=trt.float32):
        value = np.ascontiguousarray(value, dtype=np.float32)
        if dtype == trt.float32:
            return net.add_constant(value.shape, value).get_output(0)
        data = torch.from_numpy(value).to(torch_type).view(torch.int16).numpy()
        retained.append(data)
        weights_16 = trt.Weights(dtype, data.ctypes.data, data.size)
        return net.add_constant(value.shape, weights_16).get_output(0)

    def cast(x, dtype):
        return x if x.dtype == dtype else net.add_cast(x, dtype).get_output(0)

    def add(a, b):
        return net.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(a, b):
        return net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def reshape(x, shape, transpose=None):
        layer = net.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(x, weight, bias):
        out = net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, constant(weight, work), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return add(out, constant(bias.reshape(1, -1), work))

    def norm(x, name):
        layer = net.add_normalization(
            x,
            constant(weights[name + ".weight"].reshape(1, -1)),
            constant(weights[name + ".bias"].reshape(1, -1)),
            1 << 1,
        )
        layer.epsilon = cfg["layer_norm_eps"]
        return layer.get_output(0)

    cos, sin = _rotary_tables(length, dim, grid)
    cos, sin = constant(cos), constant(sin)
    pairs = np.arange(dim, dtype=np.int32).reshape(-1, 2)[:, ::-1].reshape(-1)
    pairs = net.add_constant((dim,), np.ascontiguousarray(pairs)).get_output(0)

    def rope(x):
        x = cast(x, trt.float32)
        swapped = net.add_gather(x, pairs, 3).get_output(0)
        return cast(add(mul(x, cos), mul(swapped, sin)), work)

    for index in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}"
        attention = prefix + ".attention."
        qkv_weight = np.concatenate(
            [weights[attention + "query.weight"] * dim**-0.5]
            + [weights[attention + name + ".weight"] for name in ("key", "value")]
        )
        qkv_bias = np.concatenate(
            [weights[attention + "query.bias"] * dim**-0.5]
            + [weights[attention + name + ".bias"] for name in ("key", "value")]
        )
        qkv = linear(cast(norm(hidden, prefix + ".norm1"), work), qkv_weight, qkv_bias)
        qkv = reshape(qkv, (length, 3, heads, dim), (1, 2, 0, 3))
        query, key, value = [
            net.add_slice(qkv, (part, 0, 0, 0), (1, heads, length, dim), (1, 1, 1, 1)).get_output(0)
            for part in range(3)
        ]
        # FP32 attention: in fp16 it adds a third of the 16-bit error at the same speed. The
        # rotated query and key pass through ``work`` first: TensorRT 11.5 finds no tactic
        # when the FP32 rotary output feeds the FP32 attention directly.
        layer = net.add_attention(
            cast(rope(query), trt.float32),
            cast(rope(key), trt.float32),
            cast(value, trt.float32),
            trt.AttentionNormalizationOp.SOFTMAX,
            False,
        )
        layer.decomposable = True
        merged = net.add_shuffle(cast(layer.get_output(0), work))
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (length, width)
        projected = linear(
            merged.get_output(0),
            weights[attention + "proj.weight"],
            weights[attention + "proj.bias"],
        )
        hidden = add(hidden, cast(projected, trt.float32))
        inner = linear(
            cast(norm(hidden, prefix + ".norm2"), work),
            weights[prefix + ".mlp.fc1.weight"],
            weights[prefix + ".mlp.fc1.bias"],
        )
        inner = net.add_activation(inner, trt.ActivationType.GELU_ERF).get_output(0)
        outer = linear(
            inner, weights[prefix + ".mlp.fc2.weight"], weights[prefix + ".mlp.fc2.bias"]
        )
        hidden = add(hidden, cast(outer, trt.float32))
    return norm(hidden, "encoder.layernorm"), retained


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("vjepa2 does not support dynamic_kv_cache")
    if request.task != "video_to_token_features" or request.backend != "trt":
        raise ValueError("V-JEPA2 requires video_to_token_features with backend=trt")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    preprocessing = json.loads((directory / "video_preprocessor_config.json").read_text())
    frames, size = cfg["frames_per_clip"], cfg["crop_size"]
    if (
        request.precision not in _WORK_TYPES
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.image_height not in (None, size)
        or request.image_width not in (None, size)
        or request.video_num_frames not in (None, frames)
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "V-JEPA2 supports one fp16 or fp32 clip at its checkpoint's frame count and crop size"
        )
    if (
        cfg["model_type"] != "vjepa2"
        or cfg["hidden_act"] != "gelu"
        or cfg["use_SiLU"]
        or not preprocessing["do_resize"]
        or not preprocessing["do_center_crop"]
        or not preprocessing["do_rescale"]
        or not preprocessing["do_normalize"]
        or preprocessing["resample"] != 2
        or preprocessing["image_mean"] != [0.485, 0.456, 0.406]
        or preprocessing["image_std"] != [0.229, 0.224, 0.225]
        or preprocessing["rescale_factor"] != 1 / 255
        or preprocessing["crop_size"] != dict(height=size, width=size)
        or preprocessing["size"]["shortest_edge"] < size
    ):
        raise ValueError("Unsupported V-JEPA2 encoder or video preprocessing")
    patch, tubelet, width, heads = [
        cfg[key] for key in ("patch_size", "tubelet_size", "hidden_size", "num_attention_heads")
    ]
    if frames % tubelet or size % patch or width % heads:
        raise ValueError("V-JEPA2 profile must contain complete spatiotemporal patches")
    grid = size // patch
    temporal = frames // tubelet
    length = temporal * grid * grid
    dim = width // heads
    rotary_dim = 2 * ((dim // 3) // 2)
    if not rotary_dim:
        raise ValueError("V-JEPA2 requires nonempty rotary dimensions for all three axes")
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as handle:
        weights = {
            key: handle.get_tensor(key).float().numpy()
            for key in handle.keys()
            if key.startswith("encoder.")
        }
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)

    def const(value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        return net.add_constant(value.shape, value).get_output(0)

    def add(a, b):
        return net.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(a, b):
        return net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(x, name):
        return g.add_linear(net, x, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(x, name):
        return g.add_layer_norm(
            net, x, weights[name + ".weight"], weights[name + ".bias"], cfg["layer_norm_eps"]
        )

    def split_heads(x):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, length, heads, dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    from .native_kernels import add_fp32_kernel

    def rope(x):
        return add_fp32_kernel(
            net,
            "rotary",
            [x],
            x.shape,
            [{"type": "int", "value": grid}],
        )

    pixels = net.add_input("pixel_values", trt.float32, (1, 3, frames, size, size))
    prefix = "encoder.embeddings.patch_embeddings.proj"
    convolution = net.add_convolution_nd(
        pixels,
        width,
        (tubelet, patch, patch),
        weights[prefix + ".weight"],
        weights[prefix + ".bias"],
    )
    convolution.stride_nd = (tubelet, patch, patch)
    flat = net.add_shuffle(convolution.get_output(0))
    flat.reshape_dims = (width, length)
    flat.second_transpose = (1, 0)
    hidden = flat.get_output(0)
    work = _WORK_TYPES[request.precision]
    if work != trt.float32:
        # ``retained`` owns the 16-bit weight buffers until the engine is built.
        hidden, retained = _encode_16bit(net, hidden, weights, cfg, work, length, grid)
        hidden.name = "features"
        net.mark_output(hidden)
        _serialize(builder, net, options, writer, request, cfg, preprocessing)
        del retained
        return
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}"
        normalized = norm(hidden, prefix + ".norm1")
        query, key, value = [
            split_heads(linear(normalized, prefix + ".attention." + name))
            for name in ("query", "key", "value")
        ]
        scores = net.add_matrix_multiply(
            rope(query), trt.MatrixOperation.NONE, rope(key), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = mul(scores, const(np.full((1, 1, 1, 1), dim**-0.5)))
        probabilities = add_fp32_kernel(net, "softmax", [scores], scores.shape)
        context = net.add_matrix_multiply(
            probabilities, trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = net.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (length, width)
        hidden = add(hidden, linear(merged.get_output(0), prefix + ".attention.proj"))
        inner = linear(norm(hidden, prefix + ".norm2"), prefix + ".mlp.fc1")
        inner = add_fp32_kernel(net, "gelu", [inner], inner.shape)
        hidden = add(hidden, linear(inner, prefix + ".mlp.fc2"))
    hidden = norm(hidden, "encoder.layernorm")
    hidden.name = "features"
    net.mark_output(hidden)
    _serialize(builder, net, options, writer, request, cfg, preprocessing)


def _serialize(builder, net, options, writer, request, cfg, preprocessing):
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("V-JEPA2 encoder build failed")
    size, patch, tubelet = cfg["crop_size"], cfg["patch_size"], cfg["tubelet_size"]
    writer.set_header(family="vjepa2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_json(
        "runtime.json",
        dict(
            frames=cfg["frames_per_clip"],
            size=size,
            shortest_edge=preprocessing["size"]["shortest_edge"],
            patch=patch,
            tubelet=tubelet,
            grid=size // patch,
            grid_frames=cfg["frames_per_clip"] // tubelet,
            hidden_size=cfg["hidden_size"],
        ),
    )
