# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ViLT VQA with masked full-image patches and a learned answer classifier."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from .quantization import calibrate_vilt

CANVAS = 640
PATCH = 32
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_engine(weights, cfg, length, verbose=False, precision="fp32", quant_ctx=None):
    """One VQA engine. Matmuls, attention and activations run in ``precision`` (fp16 or
    fp32); layer norms take their statistics in fp32 and the logits are fp32."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    if precision == "fp32":
        options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(
            options, "all_build_routes", ""
        ):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    work_np, work_trt = (
        (np.float16, trt.float16) if precision == "fp16" else (np.float32, trt.float32)
    )
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    dim = width // heads
    patches = (CANVAS // PATCH) ** 2
    count = length + patches + 1

    def const(value, dtype=work_np):
        value = np.ascontiguousarray(value, dtype=dtype)
        return net.add_constant(value.shape, value).get_output(0)

    def cast(x, dtype):
        return x if x.dtype == dtype else net.add_cast(x, dtype).get_output(0)

    def op(a, b, kind):
        return net.add_elementwise(a, b, kind).get_output(0)

    def add(a, b):
        return op(a, b, trt.ElementWiseOperation.SUM)

    def linear(x, key):
        matmul = quant_ctx.matmul(key) if quant_ctx is not None else None
        if matmul is not None:
            output = matmul(net, x)
        else:
            output = net.add_matrix_multiply(
                x,
                trt.MatrixOperation.NONE,
                const(weights[key + ".weight"]),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        return add(output, const(weights[key + ".bias"].reshape(1, -1)))

    def norm(x, key, eps=None):
        # The statistics are taken in fp32 whatever the work precision.
        layer = net.add_normalization(
            cast(x, trt.float32),
            const(weights[key + ".weight"].reshape(1, -1), np.float32),
            const(weights[key + ".bias"].reshape(1, -1), np.float32),
            2,
        )
        layer.epsilon = cfg["layer_norm_eps"] if eps is None else eps
        return cast(layer.get_output(0), x.dtype)

    def concat(tensors, axis):
        layer = net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    ids = net.add_input("input_ids", trt.int32, (length,))
    valid = net.add_input("attention_mask", trt.int32, (length,))
    pixels = cast(net.add_input("pixel_values", trt.float32, (1, 3, CANVAS, CANVAS)), work_trt)
    image_positions = cast(
        net.add_input("image_positions", trt.float32, (patches + 1, width)), work_trt
    )
    image_valid = net.add_input("image_mask", trt.int32, (patches + 1,))
    prefix = "vilt.embeddings"
    text = net.add_gather(
        const(weights[prefix + ".text_embeddings.word_embeddings.weight"]), ids, 0
    ).get_output(0)
    text = add(text, const(weights[prefix + ".text_embeddings.token_type_embeddings.weight"][0:1]))
    text = add(
        text, const(weights[prefix + ".text_embeddings.position_embeddings.weight"][:length])
    )
    text = norm(text, prefix + ".text_embeddings.LayerNorm")
    text = add(text, const(weights[prefix + ".token_type_embeddings.weight"][0:1]))
    projection = prefix + ".patch_embeddings.projection"
    conv_weight = np.ascontiguousarray(weights[projection + ".weight"], dtype=work_np)
    conv_bias = np.ascontiguousarray(weights[projection + ".bias"], dtype=work_np)
    conv = net.add_convolution_nd(pixels, width, (PATCH, PATCH), conv_weight, conv_bias)
    conv.stride_nd = (PATCH, PATCH)
    layer = net.add_shuffle(conv.get_output(0))
    layer.reshape_dims = (width, patches)
    layer.second_transpose = (1, 0)
    image = concat(
        [const(weights[prefix + ".cls_token"].reshape(1, width)), layer.get_output(0)], 0
    )
    image = add(
        add(image, image_positions), const(weights[prefix + ".token_type_embeddings.weight"][1:2])
    )
    hidden = concat([text, image], 0)
    valid = net.add_cast(concat([valid, image_valid], 0), trt.float32).get_output(0)
    mask = op(const(np.ones(1), np.float32), valid, trt.ElementWiseOperation.SUB)
    # The padding penalty must stay finite in the work type: -1e9 is -inf in fp16.
    penalty = -1e9 if work_trt == trt.float32 else -3.0e4
    mask = op(mask, const(np.array([penalty]), np.float32), trt.ElementWiseOperation.PROD)
    layer = net.add_shuffle(cast(mask, work_trt))
    layer.reshape_dims = (1, 1, 1, count)
    mask = layer.get_output(0)

    def split(x):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, count, heads, dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    for index in range(cfg["num_hidden_layers"]):
        prefix = f"vilt.encoder.layer.{index}"
        normalized = norm(hidden, prefix + ".layernorm_before")
        q, k, v = [
            split(linear(normalized, prefix + ".attention.attention." + name))
            for name in ("query", "key", "value")
        ]
        scores = net.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = add(
            op(scores, const(np.array([[[[dim**-0.5]]]])), trt.ElementWiseOperation.PROD), mask
        )
        softmax = net.add_softmax(scores)
        softmax.axes = 8
        context = net.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        layer = net.add_shuffle(context)
        layer.first_transpose = (0, 2, 1, 3)
        layer.reshape_dims = (count, width)
        hidden = add(hidden, linear(layer.get_output(0), prefix + ".attention.output.dense"))
        mlp = linear(norm(hidden, prefix + ".layernorm_after"), prefix + ".intermediate.dense")
        mlp = net.add_activation(mlp, trt.ActivationType.GELU_ERF).get_output(0)
        hidden = add(hidden, linear(mlp, prefix + ".output.dense"))
    hidden = norm(hidden, "vilt.layernorm")
    first = net.add_slice(hidden, (0, 0), (1, width), (1, 1)).get_output(0)
    pooled = net.add_activation(
        linear(first, "vilt.pooler.dense"), trt.ActivationType.TANH
    ).get_output(0)
    answer = norm(linear(pooled, "classifier.0"), "classifier.1", 1e-5)
    answer = net.add_activation(answer, trt.ActivationType.GELU_ERF).get_output(0)
    logits = cast(linear(answer, "classifier.3"), trt.float32)
    logits.name = "logits"
    net.mark_output(logits)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("ViLT VQA engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "images_text_to_text" or request.backend != "trt":
        raise ValueError("ViLT VQA requires images_text_to_text with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("vilt does not support dynamic_kv_cache")
    if (
        request.precision not in ("fp16", "fp32")
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "ViLT VQA supports one fp16 or fp32 image/question with checkpoint resizing, "
            "quantization fp8 or none"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("vilt does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    length = request.max_sequence_length or cfg["max_position_embeddings"]
    if not 2 <= length <= min(40, cfg["max_position_embeddings"]):
        raise ValueError(
            "ViLT question profile must fit the checkpoint position table and the 40-token runtime limit"
        )
    if cfg["patch_size"] != PATCH or cfg.get("max_image_length", -1) != -1:
        raise ValueError("ViLT VQA requires all image patches with patch_size=32")
    import torch

    weights = {
        key: value.float().numpy()
        for key, value in torch.load(
            directory / "pytorch_model.bin", map_location="cpu", weights_only=True
        ).items()
    }
    labels = [cfg["id2label"][str(index)] for index in range(len(cfg["id2label"]))]
    writer.set_header(family="vilt", task=request.task, backend=request.backend)
    # fp8: the projections are quantized from the original checkpoint, so the weights
    # above stay as shipped and only the Q/DQ constants of quantized projections are new.
    quant_ctx = None
    if request.quantization == "fp8":
        quant_ctx = calibrate_vilt(weights, cfg, "fp8", precision=request.precision)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, length, request.verbose, request.precision, quant_ctx),
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_bytes(
        "image_positions.f32",
        weights["vilt.embeddings.position_embeddings"].astype("<f4").tobytes(),
    )
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=cfg["hidden_size"],
            image_size=cfg["image_size"],
            labels=labels,
        ),
    )
