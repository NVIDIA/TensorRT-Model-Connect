# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMv2 vision branch, learned attention pooling, and visual projection.

fp16 (the default) runs the projections, the SwiGLU, the attention and the attention pooling in
float16. The residual stream, the RMS normalization statistics, the patch convolution, the
learned positions and the final L2 normalization stay float32, and the engine input and output
are float32 at every precision, so the runtime is the same. fp32 keeps the float32 engine with
TF32 off. ``quantization="fp8"`` (with fp16) runs the attention and feed-forward projections of
the blocks as FP8 GEMMs, see ``quantization.py``.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

PRECISIONS = ("fp16", "fp32")
QUANTIZATIONS = (None, "none", "fp8")


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "aimv2" or model.get("architectures") != ["Aimv2Model"]:
        raise ValueError("aimv2 requires Aimv2Model metadata")
    cfg = model["vision_config"]
    if (
        cfg.get("hidden_act") != "silu"
        or cfg.get("is_native", False)
        or cfg.get("is_causal", False)
        or not cfg.get("use_head", False)
        or cfg.get("num_queries", 1) != 1
        or cfg.get("num_channels", 3) != 3
    ):
        raise NotImplementedError(
            "aimv2 supports RGB learned-position vision with SiLU and one attention-pooling query"
        )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "patch_size",
        "image_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"aimv2 requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or cfg["image_size"] % cfg["patch_size"]:
        raise ValueError("aimv2 requires complete attention heads and image patches")
    projection = model["projection_dim"]
    if type(projection) is not int or projection < 1:
        raise ValueError("aimv2 projection dimension must be positive")
    if not math.isfinite(cfg["rms_norm_eps"]) or cfg["rms_norm_eps"] <= 0:
        raise ValueError("aimv2 RMS epsilon must be positive and finite")
    size = cfg["image_size"]
    edge = processor.get("size", {}).get("shortest_edge", 0)
    if (
        processor.get("crop_size") != {"height": size, "width": size}
        or type(edge) is not int
        or edge < size
    ):
        raise NotImplementedError("aimv2 requires the checkpoint center crop")
    if (
        processor.get("resample", 3) != 3
        or not all(
            processor.get(key, True)
            for key in (
                "do_resize",
                "do_center_crop",
                "do_rescale",
                "do_normalize",
                "do_convert_rgb",
            )
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "aimv2 requires bicubic RGB resize, center crop, and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("aimv2 requires finite RGB means and positive deviations")
    return dict(cfg, projection_dim=projection), {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": edge,
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
        "hidden_size": projection,
    }


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant_ctx=None):
    """Serialize the engine in ``precision`` (fp16 or fp32), FP8 projections with ``quant_ctx``."""
    if precision not in PRECISIONS:
        raise ValueError(f"aimv2 builds {' or '.join(PRECISIONS)}, got {precision!r}")
    if quant_ctx is not None and precision != "fp16":
        raise ValueError("aimv2 FP8 builds need fp16")
    # TensorRT keeps only a pointer to constant data until the engine is built, and a float16
    # copy of a float32 checkpoint tensor has no other owner: hold every buffer here.
    buffers = []
    plan = _build_engine(
        weights, cfg, buffers, verbose=verbose, precision=precision, quant_ctx=quant_ctx
    )
    buffers.clear()
    return plan


def _build_engine(weights, cfg, buffers, *, verbose, precision, quant_ctx):
    work, work_np = (trt.float16, np.float16) if precision == "fp16" else (trt.float32, np.float32)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(settings)
    size, patch, width, heads = (
        cfg[k] for k in ("image_size", "patch_size", "hidden_size", "num_attention_heads")
    )
    length, head_dim = (size // patch) ** 2, width // heads

    def constant(values, dtype=np.float32):
        values = np.ascontiguousarray(values, dtype=dtype)
        buffers.append(values)
        return network.add_constant(values.shape, values).get_output(0)

    def scalar(value, rank, dtype=np.float32):
        return constant(np.full((1,) * rank, value), dtype)

    def cast(source, dtype):
        return source if source.dtype == dtype else network.add_cast(source, dtype).get_output(0)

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

    def linear(source, prefix, quantized=None):
        """``source @ weight.T + bias``; ``quantized`` is the FP8 Q/DQ of ``source``."""
        rank = len(source.shape)
        if quantized is not None:
            output = quant_ctx.matmul(network, quantized, prefix)
        else:
            weight = weights[prefix + ".weight"]
            table = constant(weight.reshape((1,) * (rank - 2) + weight.shape), work_np)
            output = network.add_matrix_multiply(
                source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        if prefix + ".bias" in weights:
            output = add(
                output,
                constant(weights[prefix + ".bias"].reshape((1,) * (rank - 1) + (-1,)), work_np),
            )
        return output

    def rms(source, prefix):
        """RMS normalization of a float32 tensor, computed in float32."""
        rank = len(source.shape)
        squared = multiply(source, source)
        mean = network.add_reduce(
            squared, trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        deviation = network.add_unary(
            add(mean, scalar(cfg["rms_norm_eps"], rank)), trt.UnaryOperation.SQRT
        ).get_output(0)
        inverse = network.add_unary(deviation, trt.UnaryOperation.RECIP).get_output(0)
        normalized = multiply(source, inverse)
        return multiply(
            normalized, constant(weights[prefix + ".weight"].reshape((1,) * (rank - 1) + (width,)))
        )

    def quantize(source, prefixes):
        """The shared FP8 Q/DQ of ``source`` when ``prefixes`` are quantized, else None."""
        if quant_ctx is None or not all(quant_ctx.should_quantize(p) for p in prefixes):
            return None
        return quant_ctx.quantize_input(network, source, prefixes)

    def heads_layout(source, rows):
        return shuffle(source, (1, rows, heads, head_dim), (0, 2, 1, 3))

    def attention(q, k, v, rows):
        # Scale the query before the product so large scores cannot overflow float16.
        q = multiply(q, scalar(head_dim**-0.5, 4, work_np))
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        output = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        output = shuffle(output, (1, heads, rows, head_dim), (0, 2, 1, 3))
        return shuffle(output, (1, rows, width))

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = np.ascontiguousarray(weights["vision_model.embeddings.patch_embed.weight"])
    bias = np.ascontiguousarray(weights["vision_model.embeddings.patch_embed.bias"])
    if kernel.shape != (width, 3, patch, patch):
        raise ValueError("aimv2 patch weights disagree with its metadata")
    embedded = network.add_convolution_nd(
        pixels, width, (patch, patch), trt.Weights(kernel), trt.Weights(bias)
    )
    embedded.stride_nd = (patch, patch)
    hidden = shuffle(embedded.get_output(0), (1, width, length), (0, 2, 1))
    hidden = rms(hidden, "vision_model.embeddings.rms_norm")
    positions = weights["vision_model.embeddings.position_embedding.weight"]
    if positions.shape != (length, width):
        raise ValueError("aimv2 learned positions disagree with the pixel grid")
    hidden = add(hidden, constant(positions[None]))
    depth = {int(k.split(".")[3]) for k in weights if k.startswith("vision_model.encoder.layers.")}
    if depth != set(range(cfg["num_hidden_layers"])):
        raise ValueError("aimv2 encoder depth disagrees with its checkpoint")
    # The residual stream stays float32; the branches of the blocks run in the work precision.
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        source = cast(rms(hidden, prefix + ".rms_norm1"), work)
        names = [prefix + f".attention.{name}_proj" for name in ("q", "k", "v")]
        quantized = quantize(source, names)
        q, k, v = [heads_layout(linear(source, name, quantized), length) for name in names]
        context = attention(q, k, v, length)
        name = prefix + ".attention.out_proj"
        attended = linear(context, name, quantize(context, [name]))
        hidden = add(hidden, cast(attended, trt.float32))
        source = cast(rms(hidden, prefix + ".rms_norm2"), work)
        names = [prefix + ".ffn.gate_proj", prefix + ".ffn.up_proj"]
        quantized = quantize(source, names)
        gate = linear(source, names[0], quantized)
        gate = multiply(
            gate, network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        )
        inner = multiply(gate, linear(source, names[1], quantized))
        name = prefix + ".ffn.down_proj"
        hidden = add(hidden, cast(linear(inner, name, quantize(inner, [name])), trt.float32))
    hidden = cast(rms(hidden, "vision_model.rms_norm"), work)
    q = heads_layout(constant(weights["vision_model.head.cls_token"], work_np), 1)
    k, v = [
        heads_layout(linear(hidden, f"vision_model.head.{name}_proj"), length)
        for name in ("k", "v")
    ]
    pooled = shuffle(attention(q, k, v, 1), (1, width))
    pooled = linear(pooled, "vision_model.head.output_proj")
    projected = cast(linear(pooled, "visual_projection"), trt.float32)
    if tuple(projected.shape) != (1, cfg["projection_dim"]):
        raise ValueError("aimv2 visual projection disagrees with its metadata")
    squared = multiply(projected, projected)
    norm = network.add_reduce(squared, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    norm = network.add_unary(norm, trt.UnaryOperation.SQRT).get_output(0)
    embedding = operation(projected, norm, trt.ElementWiseOperation.DIV)
    embedding.name = "pooled_features"
    network.mark_output(embedding)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("aimv2 engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_embedding" or request.backend != "trt":
        raise ValueError("aimv2 supports image_to_embedding on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in QUANTIZATIONS:
        raise NotImplementedError("aimv2 supports fp16 and fp32, and fp8 quantization with fp16")
    quantized = request.quantization not in (None, "none")
    if quantized and request.precision != "fp16":
        raise NotImplementedError("aimv2 fp8 quantization requires fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("aimv2 supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("aimv2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("aimv2 does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.max_sequence_length,
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError(
            "aimv2 uses the checkpoint image resolution and has no language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    quant_ctx = None
    if quantized:
        from .quantization import build_quant_context

        quant_ctx = build_quant_context(cfg, runtime, weights, request.quantization)
    writer.set_header(family="aimv2", task=request.task, backend=request.backend)
    plan = build_engine(
        weights, cfg, verbose=request.verbose, precision=request.precision, quant_ctx=quant_ctx
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", runtime)
