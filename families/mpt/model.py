# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native FP32 continuation bundle from a legacy MPT checkpoint."""

from pathlib import Path

from packaging.version import Version

from .config import parse_config, read_json, sequence_limit, weight_shapes
from .graph import build_engine
from .tokenizer import load_tokenizer


def load_state(directory: Path, config):
    import torch

    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("MPT legacy weights require PyTorch 2.10.0 or later")
    state = torch.load(
        directory / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    shapes = weight_shapes(config)
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError("MPT checkpoint has an unexpected tensor inventory")
    for name, shape in shapes.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.dtype != torch.float32
            or tuple(value.shape) != shape
        ):
            raise ValueError(f"MPT tensor {name} must be a dense FP32 tensor of shape {shape}")
        if not torch.isfinite(value).all():
            raise ValueError(f"MPT tensor {name} contains non-finite values")
    return state


def build(request, writer):
    if (request.family, request.task, request.backend) != ("mpt", "text_continuation", "trt"):
        raise ValueError("MPT builds only the TensorRT text_continuation task")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise ValueError("MPT requires unquantized FP32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mpt does not support dynamic_kv_cache")
    if (
        (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size)
        != (1, 1, 1)
        or request.fp32_layers
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
                request.mtp_seq_len,
                request.graph_transform,
            )
        )
    ):
        raise ValueError("MPT requires a single request and GPU without build overrides")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mpt does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    config = parse_config(read_json(directory / "config.json"))
    context = sequence_limit(config, request.max_sequence_length)
    tokenizer = load_tokenizer(directory / "tokenizer.json", config.vocabulary)
    state = load_state(directory, config)
    weights = {name: tensor.numpy() for name, tensor in state.items()}
    plan = build_engine(config, weights, context, verbose=request.verbose)
    writer.set_header(family="mpt", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "context": context,
            "vocabulary": config.vocabulary,
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
