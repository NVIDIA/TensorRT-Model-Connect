# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and lower the published LongCat2 NVFP4 expert weights."""
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
BLOCK = 16
TENSOR_SUFFIXES = ("weight", "weight_scale", "weight_scale_2", "input_scale")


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


def _checkpoint_config(checkpoint: Path):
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
    return config


def _read_expert(config, layer, expert, load_tensor):
    hidden = int(config["hidden_size"])
    intermediate = int(config["expert_ffn_hidden_size"])
    if any(dimension < BLOCK or dimension % BLOCK for dimension in (hidden, intermediate)):
        raise ValueError("LongCat2 expert dimensions must be positive multiples of the FP4 block size")
    shapes = ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
    projections = {}
    for name, (rows, columns) in zip(PROJECTIONS, shapes, strict=True):
        stem = f"model.layers.{layer}.mlp.experts.{expert}.{name}"
        packed, scales, weight_scale, input_scale = (
            load_tensor(f"{stem}.{suffix}") for suffix in TENSOR_SUFFIXES
        )
        decoded_scales = scales.float()
        weight_scale = weight_scale.float().numpy().reshape(-1)
        input_scale = input_scale.float().numpy().reshape(-1)
        if (
            packed.dtype != torch.uint8
            or tuple(packed.shape) != (rows, columns // 2)
            or scales.dtype != torch.float8_e4m3fn
            or tuple(scales.shape) != (rows, columns // BLOCK)
            or not torch.isfinite(decoded_scales).all()
            or (decoded_scales < 0).any()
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


def load_first_expert(checkpoint: Path, shard: Path):
    """Load layer zero's first expert from a standalone checkpoint shard."""
    config = _checkpoint_config(checkpoint)
    with safe_open(shard, framework="pt", device="cpu") as tensors:
        return _read_expert(config, 0, 0, tensors.get_tensor)


class ExpertCheckpoint:
    """Read routed experts from the publisher's Safetensors index."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.config = _checkpoint_config(directory)
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        self.locations = index.get("weight_map")
        if not isinstance(self.locations, dict):
            raise ValueError("LongCat2 checkpoint index requires a weight_map object")

    def load_expert(self, layer: int, expert: int):
        if type(layer) is not int or not 0 <= layer < int(self.config["num_hidden_layers"]):
            raise ValueError(f"Invalid LongCat2 layer index: {layer}")
        if type(expert) is not int or not 0 <= expert < int(self.config["n_routed_experts"]):
            raise ValueError(f"Invalid LongCat2 routed expert index: {expert}")
        with ExitStack() as stack:
            shards = {}

            def load_tensor(key):
                filename = self.locations.get(key)
                if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(
                    ".safetensors"
                ):
                    raise ValueError(f"LongCat2 checkpoint has no valid shard for {key}")
                if filename not in shards:
                    path = self.directory / filename
                    if not path.is_file():
                        raise FileNotFoundError(f"LongCat2 checkpoint shard is missing: {filename}")
                    shards[filename] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                return shards[filename].get_tensor(key)

            return _read_expert(self.config, layer, expert, load_tensor)


def build_expert(projections, tokens: int, logger, *, quantize_activations: bool):
    import tensorrt as trt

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
