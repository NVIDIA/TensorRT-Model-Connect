# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Pi 0 vision-language prefix and one state-conditioned flow step."""

from pathlib import Path
from typing import TYPE_CHECKING

from .config import IMAGE_TOKENS, load_config
from .support import TASK
from .tokenizer import check_vocabulary, load_tokenizer_model
from .tokenizer_export import convert_paligemma_tokenizer_model


# Build precision -> TensorRT type of the stored matmul weights and the matmuls. Norms, softmax,
# rotary angles, the residual stream and every engine input and output stay float32.
_PRECISIONS = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


if TYPE_CHECKING:
    from tensorrt_model_connect.bundle_writer import BundleWriter
    from tensorrt_model_connect.build import BuildRequest


def _serialize(config, weights, declare, verbose, dtype):
    import tensorrt as trt

    from . import graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    try:
        declare(network, weights, config, dtype)
        plan = builder.build_serialized_network(network, settings)
    finally:
        graph._TYPED_CONSTANTS.clear()
    if plan is None:
        raise RuntimeError(f"Pi 0 TensorRT build failed for {declare.__name__}")
    return bytes(plan)


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.task != TASK or request.backend != "trt" or request.precision not in _PRECISIONS:
        raise ValueError(f"Pi 0 supports task={TASK}, backend=trt, precision fp32, fp16 or bf16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Pi 0 supports batch size one and a single device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pi0 does not support dynamic_kv_cache")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None or request.quantization not in (None, "none")
        or request.fp32_layers
    ):
        raise ValueError("Pi 0 does not support video, MTP, quantization or layer overrides")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    if (
        request.max_sequence_length not in (None, config.tokenizer_max_length)
        or request.image_height not in (None, config.camera_height)
        or request.image_width not in (None, config.camera_width)
    ):
        raise ValueError("Pi 0 input sizes are fixed by the checkpoint processor")
    tokenizer, meta = convert_paligemma_tokenizer_model(load_tokenizer_model(model_dir))
    check_vocabulary(meta)

    from .checkpoint import load_checkpoint
    from .denoise import build_denoise
    from .prefix import build_prefix

    import tensorrt as trt

    dtype = getattr(trt, _PRECISIONS[request.precision])
    weights = load_checkpoint(model_dir)
    writer.set_header(family="pi0", task=request.task, backend=request.backend)
    writer.add_bytes("prefix.plan", _serialize(config, weights, build_prefix, request.verbose, dtype))
    writer.add_bytes("denoise.plan", _serialize(config, weights, build_denoise, request.verbose, dtype))
    writer.add_bytes("tokenizer.bpe", tokenizer)
    writer.add_json("runtime.json", {
        "cameras": list(config.cameras),
        "camera_height": config.camera_height,
        "camera_width": config.camera_width,
        "tokens_per_image": IMAGE_TOKENS,
        "prompt_tokens": config.tokenizer_max_length,
        "prefix_tokens": config.prefix_tokens,
        "chunk_size": config.chunk_size,
        "state_dim": config.state_dim,
        "max_state_dim": config.max_state_dim,
        "action_dim": config.action_dim,
        "max_action_dim": config.max_action_dim,
        "num_inference_steps": config.num_inference_steps,
    })
