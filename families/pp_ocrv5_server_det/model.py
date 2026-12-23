# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a dynamic-shape fp16 (default) or FP32 TensorRT detector from safetensors."""

import json
from pathlib import Path

from .support import validate_model, validate_processor
from .weights import rescale_neck, validate_weight_shapes


def _read_config(path):
    def unique_pairs(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"duplicate PP-OCRv5 config field: {key}")
            values[key] = value
        return values

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def _engine_weights(weights, precision):
    """Rescale the neck and cast convolution parameters; batch norms stay FP32 until folded."""
    import numpy as np

    weights = rescale_neck(weights)
    if precision == "fp32":
        return weights
    norms = {key.rsplit(".", 1)[0] for key in weights if key.endswith(".running_mean")}
    return {
        key: value if key.rsplit(".", 1)[0] in norms else value.astype(np.float16)
        for key, value in weights.items()
    }


def _build_engine(weights, verbose, precision="fp16"):
    import tensorrt as trt

    from .graph import build_probability_map

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, -1, -1))
    constants = []
    # Input pixels and the output probability map stay FP32; an fp16 engine casts at both ends.
    hidden = pixels if precision == "fp32" else network.add_cast(pixels, trt.float16).get_output(0)
    probability = build_probability_map(
        network, hidden, _engine_weights(weights, precision), constants
    )
    if precision != "fp32":
        probability = network.add_cast(probability, trt.float32).get_output(0)
    probability.name = "probability"
    network.mark_output(probability)
    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", (1, 3, 32, 32), (1, 3, 640, 640), (1, 3, 960, 960))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("could not register the detector image profile")
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build the PP-OCRv5 server detector")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_boxes" or request.backend != "trt":
        raise ValueError("pp_ocrv5_server_det supports image_to_boxes on the trt backend")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_ocrv5_server_det does not support dynamic_kv_cache")
    precision = request.precision.lower()
    if precision not in ("fp16", "fp32"):
        raise ValueError("pp_ocrv5_server_det supports fp16 and fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length not in (None, 1)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height not in (None, 0)
        or request.image_width not in (None, 0)
    ):
        raise ValueError(
            "pp_ocrv5_server_det requires an unquantized, dynamic-resolution image profile"
        )

    model_dir = Path(request.model_dir)
    validate_model(_read_config(model_dir / "config.json"))
    validate_processor(_read_config(model_dir / "preprocessor_config.json"))

    import numpy as np
    from safetensors import safe_open

    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as reader:
        tensors = {key: reader.get_slice(key) for key in reader.keys()}
        validate_weight_shapes({key: tensor.get_shape() for key, tensor in tensors.items()})
        for key, tensor in tensors.items():
            if tensor.get_dtype() != "F32":
                raise ValueError(f"expected float32 weights for {key}")
        weights = {key: reader.get_tensor(key) for key in tensors}
    for key, value in weights.items():
        if not np.isfinite(value).all():
            raise ValueError(f"expected finite weights for {key}")
        if key.endswith(".running_var") and np.any(value < 0):
            raise ValueError(f"expected nonnegative variance for {key}")
    plan = _build_engine(weights, request.verbose, precision)
    writer.set_header(family="pp_ocrv5_server_det", task=request.task, backend=request.backend)
    writer.add_bytes("detector.plan", plan)
