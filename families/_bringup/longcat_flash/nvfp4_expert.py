# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and lower the published LongCat2 NVFP4 expert weights."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt
import torch

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
BLOCK = 16


@dataclass(frozen=True)
class Projection:
    packed: np.ndarray
    block_scales: np.ndarray
    global_scale: np.ndarray
    input_scale: float

    @property
    def shape(self):
        rows, packed_columns = self.packed.shape
        return rows, 2 * packed_columns


def load_first_expert(checkpoint: Path, shard: Path):
    config = json.loads((checkpoint / "config.json").read_text())
    quantization = config.get("quantization_config", {})
    group = quantization.get("config_groups", {}).get("group_0", {})
    if (
        config.get("model_type") != "longcat_flash"
        or config.get("architectures") != ["LongcatFlashForCausalLM"]
        or quantization.get("quant_method") != "modelopt"
        or config.get("hidden_act", "silu") != "silu"
        or group.get("weights", {}).get("num_bits") != 4
        or group.get("weights", {}).get("group_size") != BLOCK
    ):
        raise ValueError("Unsupported LongCat2 checkpoint or quantization geometry")
    hidden = int(config["hidden_size"])
    intermediate = int(config["expert_ffn_hidden_size"])
    shapes = ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
    projections = {}
    with safe_open(shard, framework="pt", device="cpu") as tensors:
        for name, (rows, columns) in zip(PROJECTIONS, shapes, strict=True):
            stem = "model.layers.0.mlp.experts.0." + name
            packed = tensors.get_tensor(stem + ".weight")
            scales = tensors.get_tensor(stem + ".weight_scale")
            weight_scale = tensors.get_tensor(stem + ".weight_scale_2").float().numpy().reshape(-1)
            input_scale = tensors.get_tensor(stem + ".input_scale").float().numpy().reshape(-1)
            if (
                columns % BLOCK
                or packed.dtype != torch.uint8
                or tuple(packed.shape) != (rows, columns // 2)
                or scales.dtype != torch.float8_e4m3fn
                or tuple(scales.shape) != (rows, columns // BLOCK)
                or not torch.isfinite(scales.float()).all()
                or (scales.float() < 0).any()
                or any(scale.size != 1 or not np.isfinite(scale[0]) or scale[0] <= 0
                       for scale in (weight_scale, input_scale))
            ):
                raise ValueError(f"Invalid LongCat2 NVFP4 tensors for {stem}")
            projections[name] = Projection(
                np.ascontiguousarray(packed.numpy()),
                np.ascontiguousarray(scales.view(torch.uint8).numpy()),
                weight_scale,
                float(input_scale[0]),
            )
    return projections


def build_expert(projections, tokens: int, logger, *, quantize_activations: bool):
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    hidden = projections["gate_proj"].shape[1]
    input_tensor = network.add_input("hidden", trt.float32, (tokens, hidden))
    scale_buffers = []

    def project(value, name):
        projection = projections[name]
        rows, columns = projection.shape
        fp4 = trt.Weights(trt.DataType.FP4, projection.packed.ctypes.data, rows * columns)
        fp8 = trt.Weights(trt.DataType.FP8, projection.block_scales.ctypes.data, projection.block_scales.size)
        weight = network.add_constant((rows, columns), fp4).get_output(0)
        scales = network.add_constant((rows, columns // BLOCK), fp8).get_output(0)
        global_scale = network.add_constant((1,), projection.global_scale).get_output(0)
        scale_decode = network.add_dequantize(scales, global_scale, trt.float32)
        if scale_decode is None:
            raise RuntimeError(f"TensorRT rejected LongCat2 block scales for {name}")
        scales = scale_decode.get_output(0)
        decoded = network.add_dequantize(weight, scales, trt.float32)
        if decoded is None:
            raise RuntimeError(f"TensorRT rejected LongCat2 packed weights for {name}")
        decoded.axis = 1
        if quantize_activations:
            calibration = np.array([projection.input_scale], dtype=np.float32)
            scale_buffers.append(calibration)
            input_scale = network.add_constant(calibration.shape, calibration).get_output(0)
            quantized = network.add_dynamic_quantize(value, 1, BLOCK, trt.DataType.FP4, trt.DataType.FP8)
            if quantized is None:
                raise RuntimeError(f"TensorRT rejected LongCat2 activation quantization for {name}")
            quantized.set_input(1, input_scale)
            scales = network.add_dequantize(quantized.get_output(1), input_scale, trt.float32)
            activation = network.add_dequantize(quantized.get_output(0), scales.get_output(0), trt.float32)
            activation.axis = 1
            value = activation.get_output(0)
            value.name = "activation_" + name
            network.mark_output(value)
        result = network.add_matrix_multiply(value, trt.MatrixOperation.NONE, decoded.get_output(0),
                                             trt.MatrixOperation.TRANSPOSE).get_output(0)
        result.name = name
        network.mark_output(result)
        return result

    gate = project(input_tensor, "gate_proj")
    up = project(input_tensor, "up_proj")
    sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
    silu = network.add_elementwise(gate, sigmoid, trt.ElementWiseOperation.PROD).get_output(0)
    activation = network.add_elementwise(silu, up, trt.ElementWiseOperation.PROD).get_output(0)
    project(activation, "down_proj")
    built = builder.build_serialized_network(network, options)
    if built is None:
        raise RuntimeError("TensorRT could not build the LongCat2 NVFP4 expert weight path")
    return built
