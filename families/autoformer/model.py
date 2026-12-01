# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a TensorRT bundle from the Autoformer Tourism Monthly checkpoint."""

import json

PROFILE = {
    "model_type": "autoformer",
    "input_size": 1,
    "d_model": 64,
    "encoder_layers": 4,
    "decoder_layers": 4,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 4,
    "encoder_ffn_dim": 32,
    "decoder_ffn_dim": 32,
    "activation_function": "gelu",
    "moving_average": 25,
    "autocorrelation_factor": 3,
    "context_length": 24,
    "prediction_length": 24,
    "label_length": 10,
    "lags_sequence": [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 23, 24, 25, 35, 36, 37],
    "scaling": "mean",
    "distribution_output": "student_t",
    "feature_size": 22,
    "num_time_features": 2,
    "num_dynamic_real_features": 0,
    "num_static_real_features": 0,
    "num_static_categorical_features": 1,
    "cardinality": [366],
    "embedding_dimension": [2],
}


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Autoformer config contains a duplicate field: {name}")
        result[name] = value
    return result


def read_config(directory):
    config = json.loads(
        (directory / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
    )
    if not isinstance(config, dict) or config.get("architectures") != ["AutoformerForPrediction"]:
        raise ValueError("Autoformer requires the AutoformerForPrediction architecture")
    for field, expected in PROFILE.items():
        if type(config.get(field)) is not type(expected) or config[field] != expected:
            raise ValueError(f"Autoformer Tourism Monthly requires {field}={expected!r}")
    for field in ("default_scale", "scaling_dim", "keepdim", "minimum_scale"):
        if field in config:
            raise ValueError(f"Autoformer Tourism Monthly does not support overriding {field}")
    return config


def load_checkpoint(directory):
    import numpy as np
    import torch
    from transformers.utils.import_utils import check_torch_load_is_safe

    source = directory / "pytorch_model.bin"
    check_torch_load_is_safe()
    state = torch.load(source, weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not state:
        raise ValueError("Autoformer weights must contain a nonempty state dict")
    weights = {}
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Autoformer weights must contain named tensors")
        if tensor.dtype != torch.float32 or tensor.layout != torch.strided:
            raise ValueError(f"Autoformer weight {name} must be a dense float32 tensor")
        values = tensor.detach().contiguous().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Autoformer weight {name} contains non-finite values")
        weights[name] = values
    return weights


def build(request, writer):
    if request.task != "series_to_point_forecast":
        raise ValueError("Autoformer supports series_to_point_forecast")
    if request.precision != "fp32" or request.quantization or request.fp32_layers:
        raise ValueError("Autoformer requires unquantized FP32")
    if request.backend != "trt" or (
        request.max_batch_size,
        request.tensor_parallel_size,
        request.context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("Autoformer requires the TensorRT backend and a single stream on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("autoformer does not support dynamic_kv_cache")
    if (
        request.mtp_seq_len is not None
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.graph_transform is not None
    ):
        raise ValueError(
            "Autoformer does not accept custom sequence, media, cache or graph settings"
        )

    config = read_config(request.model_dir)
    weights = load_checkpoint(request.model_dir)

    import tensorrt as trt

    from .graph import AutoformerGraph

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = AutoformerGraph(network, config, weights)
    graph.populate()
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Autoformer engine")
    writer.set_header(family="autoformer", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", bytes(plan))
    writer.add_json(
        "runtime.json",
        {
            "history_length": graph.history,
            "context_length": graph.context,
            "prediction_length": graph.horizon,
            "series_count": config["cardinality"][0],
            "tensor_parallel_size": 1,
        },
    )
