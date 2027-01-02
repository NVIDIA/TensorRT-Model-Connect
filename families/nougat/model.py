# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the encoder and one-token mBART decoder for Nougat-base in fp16 (default) or FP32."""

import json

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from . import config, decoder, swin
from .support import PRECISIONS
from .weights import tensor_shapes, validate_header

_DTYPES = {"fp16": np.float16, "fp32": np.float32}


def _serialize(name, verbose, populate):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)
    populate(network)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"nougat {name} engine build failed")
    return bytes(plan)


def _weights(model_dir, expected):
    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as checkpoint:
        validate_header(checkpoint, expected)
        tensors = {name: checkpoint.get_tensor(name) for name in expected}
    for name, tensor in tensors.items():
        if tensor.dtype == np.float32 and not np.isfinite(tensor).all():
            raise ValueError(f"nougat {name} must store finite FP32 weights")
    return tensors


def build(request, writer) -> None:
    supported = (request.task, request.backend) == ("images_text_to_text", "trt")
    if not supported or request.precision not in PRECISIONS:
        raise ValueError("nougat requires images_text_to_text, trt and fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nougat does not support dynamic_kv_cache")
    unsupported = {
        "max_batch_size": request.max_batch_size != 1,
        "tensor_parallel_size": request.tensor_parallel_size != 1,
        "context_parallel_size": request.context_parallel_size != 1,
        "quantization": request.quantization not in {None, "none"},
        "fp32_layers": bool(request.fp32_layers),
        "video_num_frames": request.video_num_frames is not None,
        "mtp_seq_len": request.mtp_seq_len is not None,
        "graph_transform": request.graph_transform is not None,
    }
    for name, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"nougat does not support build option {name}")
    model = config.resolve(request.model_dir)
    enc, dec = model.encoder, model.decoder
    if request.image_height not in (None, enc.height) or request.image_width not in (
        None,
        enc.width,
    ):
        raise ValueError("nougat expects the checkpoint's 896x672 input canvas")
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = dec.max_positions
    if type(capacity) is not int or not 2 <= capacity <= dec.max_positions:
        raise ValueError(f"nougat max_sequence_length must be in [2, {dec.max_positions}]")
    weights = _weights(request.model_dir, tensor_shapes(enc, dec))
    dtype = _DTYPES[request.precision]

    def encode(network):
        pixels = network.add_input("pixel_values", trt.float32, (1, 3, enc.height, enc.width))
        states = swin.encode(network, pixels, weights, enc, dtype)
        decoder.cross_attention_inputs(network, states, weights, dec)

    def decode(network):
        decoder.decode(network, weights, dec, enc.sequence_length, capacity, dtype)

    encoder_plan = _serialize("encoder", request.verbose, encode)
    decoder_plan = _serialize("decoder", request.verbose, decode)
    writer.set_header(family="nougat", task=request.task, backend=request.backend)
    writer.add_bytes("encoder.plan", encoder_plan)
    writer.add_bytes("decoder.plan", decoder_plan)
    writer.add_json(
        "runtime.json",
        {
            "precision": request.precision,
            "image_height": enc.height,
            "image_width": enc.width,
            "resample": 2,
            "rescale_factor": 1.0 / 255.0,
            "image_mean": config._MEAN,
            "image_std": config._STD,
            "decoder_start_token_id": 0,
            "eos_token_id": 2,
            "special_token_ids": model.special_ids,
            "vocab_size": dec.vocab_size,
            "decoder_layers": dec.num_layers,
            "decoder_heads": dec.num_heads,
            "head_dim": dec.head_dim,
            "encoder_sequence_length": enc.sequence_length,
            "max_sequence_length": capacity,
        },
    )
    writer.add_bytes(
        "id_to_token.json", json.dumps(model.vocab, ensure_ascii=False).encode("utf-8")
    )
