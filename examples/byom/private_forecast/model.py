# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External TensorRT builder for the BYOM private_forecast example."""

from __future__ import annotations

import json
from pathlib import Path

from tensorrt_model_connect import BuildRequest, BundleWriter

_CONTEXT_LENGTH = 4
_PREDICTION_LENGTH = 3
_INPUT_CHANNELS = 1


def _validate_request(request: BuildRequest) -> None:
    if (request.task, request.precision, request.backend) != (
        "series_to_point_forecast",
        "fp32",
        "trt",
    ):
        raise ValueError("private_forecast requires FP32 series_to_point_forecast on trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization is not None
        or request.fp32_layers
        or request.dynamic_kv_cache
        or any(
            v is not None
            for v in (
                request.mtp_seq_len,
                request.max_sequence_length,
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.graph_transform,
            )
        )
    ):
        raise ValueError("private_forecast supports single-GPU batch size 1 without extra options")


def _load_weights(model_dir: Path):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "private_linear_forecast"
        or config.get("context_length") != _CONTEXT_LENGTH
        or config.get("prediction_length") != _PREDICTION_LENGTH
        or config.get("input_channels") != _INPUT_CHANNELS
    ):
        raise ValueError("Expected private_linear_forecast config with shape [4, 1] -> [3, 1]")

    import numpy as np
    from safetensors.numpy import load_file

    tensors = load_file(str(model_dir / "model.safetensors"))
    if set(tensors) != {"proj.weight", "proj.bias"}:
        raise ValueError("model.safetensors must contain exactly proj.weight and proj.bias")
    weight, bias = tensors["proj.weight"], tensors["proj.bias"]
    if weight.dtype != np.float32 or weight.shape != (_PREDICTION_LENGTH, _CONTEXT_LENGTH):
        raise ValueError("proj.weight must be FP32 with shape (3, 4)")
    if bias.dtype != np.float32 or bias.shape != (_PREDICTION_LENGTH,):
        raise ValueError("proj.bias must be FP32 with shape (3,)")
    if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
        raise ValueError("checkpoint weights must be finite")
    return (
        np.ascontiguousarray(weight, dtype=np.float32),
        np.ascontiguousarray(bias.reshape(1, _PREDICTION_LENGTH), dtype=np.float32),
    )


def build(request: BuildRequest, writer: BundleWriter) -> None:
    _validate_request(request)
    weight_arr, bias_arr = _load_weights(request.model_dir)

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    history = network.add_input("history", trt.float32, (1, _CONTEXT_LENGTH))
    weight_const = network.add_constant(weight_arr.shape, trt.Weights(weight_arr))
    bias_const = network.add_constant(bias_arr.shape, trt.Weights(bias_arr))
    matmul = network.add_matrix_multiply(
        history,
        trt.MatrixOperation.NONE,
        weight_const.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
    )
    forecast = network.add_elementwise(
        matmul.get_output(0),
        bias_const.get_output(0),
        trt.ElementWiseOperation.SUM,
    ).get_output(0)
    forecast.name = "forecast"
    network.mark_output(forecast)

    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build the private_forecast engine")

    writer.set_header(family="private_forecast", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", bytes(plan))
