# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native TensorRT stages for the embedded Flash-Next predictor."""

import math

import numpy as np
import tensorrt as trt


def predictor_input(network, embedding, feedback, checkpoint, eps):
    """Combine a token embedding with the final base or previous draft residual bus."""
    width, streams = 2560, 4
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid Flash-Next MTP normalization epsilon")

    def constant(data):
        return network.add_constant(data.shape, np.ascontiguousarray(data)).get_output(0)

    def cast(x, typ):
        return network.add_cast(x, typ).get_output(0)

    def reshape(x, dims):
        layer = network.add_shuffle(x)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def element(a, b, op):
        return network.add_elementwise(a, b, op).get_output(0)

    ew = trt.ElementWiseOperation

    def project(x, channels, name):
        if x.dtype != trt.float16 or tuple(x.shape)[1:] != (channels,):
            raise ValueError(f"Invalid Flash-Next MTP {name} input")
        # Normalize a full token row. In particular, the four feedback streams
        # share a denominator, but each is projected by the same width-wide matrix.
        xf = cast(x, trt.float32)
        sq = element(xf, xf, ew.PROD)
        avg = network.add_reduce(sq, trt.ReduceOperation.AVG, 2, True).get_output(0)
        den = network.add_unary(
            element(avg, constant(np.full((1, 1), eps, np.float32)), ew.SUM),
            trt.UnaryOperation.SQRT,
        ).get_output(0)
        gamma = checkpoint.bf16(f"mtp.pre_fc_norm_{name}.weight", (channels,), fp32=True)
        scaled = element(element(xf, den, ew.DIV), constant((1 + gamma)[None, :]), ew.PROD)
        rows = reshape(cast(scaled, trt.float16), (-1, width))
        weight = checkpoint.bf16(f"mtp.fc_{name}.weight", (width, width))
        result = network.add_matrix_multiply(
            cast(rows, trt.float32),
            trt.MatrixOperation.NONE,
            cast(constant(weight), trt.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return reshape(cast(result, trt.float16), (-1, channels))

    token = project(embedding, width, "embedding")
    hidden = project(feedback, streams * width, "hidden")
    tiled = network.add_concatenation([token] * streams)
    tiled.axis = 1
    return element(hidden, tiled.get_output(0), ew.SUM)


def predictor_expert(network, tokens):
    """The embedded predictor's experts use 128-by-128 FP8 blocks, not target NVFP4."""
    import ml_dtypes

    from .experts import _ExpertGraph

    g = _ExpertGraph(network)
    levels = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)

    def linear(x, name, rows, width):
        packed = network.add_input(name + "_fp8", trt.int32, (rows, width // 4))
        scale = network.add_input(name + "_scale", trt.float32, (rows // 128, width // 128))
        shape = (rows // 128, 128, width // 128, 128)
        values = g.reshape(g.unpack(packed, 8, levels), shape)
        scales = g.reshape(scale, (rows // 128, 1, width // 128, 1))
        weights = g.cast(g.op(values, scales, trt.ElementWiseOperation.PROD), trt.float16)
        mat = g.reshape(g.cast(weights, trt.float32), (rows, width))
        y = network.add_matrix_multiply(
            g.cast(x, trt.float32), trt.MatrixOperation.NONE, mat, trt.MatrixOperation.TRANSPOSE
        )
        return g.cast(y.get_output(0), trt.float16)

    gate = g.cast(linear(tokens, "gate", 640, 2560), trt.float32)
    up = linear(tokens, "up", 640, 2560)
    prob = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
    swish = g.cast(g.op(gate, prob, trt.ElementWiseOperation.PROD), trt.float16)
    return linear(g.op(swish, up, trt.ElementWiseOperation.PROD), "down", 2560, 640)


def write_predictor_expert(checkpoint, writer, expert):
    """Keep FP8 payloads intact and expand each original BF16 scale to FP32 exactly."""
    import ml_dtypes

    with writer.open_section(f"mtp.expert.{expert}.bin") as out:
        out.write(b"FMP1")
        for name, rows, width in (("gate", 640, 2560), ("up", 640, 2560), ("down", 2560, 640)):
            prefix = f"mtp.layers.0.mlp.experts.{expert}.{name}_proj."
            packed = checkpoint.tensor(prefix + "weight", ml_dtypes.float8_e4m3fn, (rows, width))
            scales = checkpoint.bf16(
                prefix + "weight_scale_inv", (rows // 128, width // 128), fp32=True
            )
            bits = packed.view(np.uint8)
            if (
                np.any((bits & 0x7F) == 0x7F)
                or not np.isfinite(scales).all()
                or np.any(scales <= 0)
            ):
                raise ValueError(f"Invalid block-FP8 Flash-Next predictor expert: {prefix}")
            out.write(memoryview(bits).cast("B"))
            out.write(memoryview(np.asarray(scales, dtype="<f4")).cast("B"))


def validate_predictor_topology(config):
    """Reject unsupported embedded predictors before writing target stages."""
    mtp = config.get("mtp", {})
    if (
        mtp.get("num_hidden_layers") != 1
        or mtp.get("layer_types") != ["full_attention"]
        or mtp.get("mtp_use_hidden_state_from_layer") is not None
        or config.get("mtp_use_dedicated_embeddings")
        or mtp.get("rope_theta") != config["rope_parameters"]["rope_theta"]
    ):
        raise ValueError("Expected a single embedded Flash-Next MTP layer with shared embeddings")


def write_predictor_layers(checkpoint, writer, config, chunk, capacity):
    """Build the checkpoint's single MTP layer and its separate stack-exit mixer."""
    from .native_decoder import _write_plan, write_layer_plan
    from .residual import collapse_residual

    eps = config["rms_norm_eps"]
    layer_cfg = dict(config, layer_types=config["mtp"]["layer_types"], ple_layer_ids=[])
    write_layer_plan(checkpoint, writer, layer_cfg, 0, chunk, capacity, predictor=True)

    def project(n, rows):
        return {
            "hyper": predictor_input(
                n,
                rows("embedding", trt.float16, 2560),
                rows("feedback", trt.float16, 10240),
                checkpoint,
                eps,
            )
        }

    def expert(n, rows):
        return {"result": predictor_expert(n, rows("tokens", trt.float16, 2560))}

    def collapse(n, rows):
        return {
            "mixed": collapse_residual(
                n, rows("hyper", trt.float16, 10240), checkpoint, eps, predictor=True
            )
        }

    for section, define in (
        ("mtp.input", project),
        ("mtp.expert", expert),
        ("mtp.collapse", collapse),
    ):
        _write_plan(writer, section + ".plan", chunk, define)
