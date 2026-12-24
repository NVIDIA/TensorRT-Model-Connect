# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the waveform-to-logits engine and its CTC runtime configuration."""

from collections.abc import Mapping
from pathlib import Path

from . import config as c


def load_weights(model_dir):
    import numpy as np
    import torch

    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError("Data2Vec Audio checkpoint must contain a tensor state dictionary")
    expected = c.expected_shapes()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys() - {c.PREFIX + "masked_spec_embed"}, key=str)
    if missing or unexpected:
        raise ValueError(f"Data2Vec Audio tensor inventory mismatch: missing {missing[:5]}, extra {unexpected[:5]}")
    weights = {}
    for name, shape in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.shape != shape:
            raise ValueError(f"Data2Vec Audio weight {name} must be an FP32 tensor of shape {shape}")
        array = value.detach().contiguous().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Data2Vec Audio weight {name} contains non-finite values")
        weights[name] = array
    return weights


def build_engine(weights, max_samples, verbose, precision="fp32", quant=None):
    import ml_dtypes  # noqa: F401
    import tensorrt as trt

    from . import graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant is not None:
        quant.configure(config)
    audio = network.add_input("audio", trt.float32, (1, 1, 1, -1))
    logits = graph.forward(network, audio, weights, precision, quant)
    logits.name = "logits"
    network.mark_output(logits)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        audio.name, (1, 1, 1, c.MIN_SAMPLES),
        (1, 1, 1, min(c.OPT_SAMPLES, max_samples)), (1, 1, 1, max_samples),
    )
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("Data2Vec Audio input optimization profile was rejected")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Data2Vec Audio TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    """Build one Data2Vec Audio Base CTC bundle for the public transcription task."""
    precision = str(request.precision).lower()
    if (request.task, request.backend) != ("speech_transcription", "trt") or precision not in ("fp16", "fp32"):
        raise ValueError("Data2Vec Audio Base requires speech_transcription with TensorRT and fp16 or fp32")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Data2Vec Audio Base supports one waveform on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("data2vec_audio does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("data2vec_audio does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None or request.video_num_frames is not None
        or request.image_width is not None or request.image_height is not None
    ):
        raise ValueError("Data2Vec Audio Base accepts only waveform build options")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(f"data2vec_audio supports quantization fp8 or none, not {quantization}")
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("data2vec_audio quantization=fp8 builds on the fp16 graph")

    max_samples = request.max_sequence_length
    if max_samples is None:
        max_samples = c.MAX_SAMPLES
    if type(max_samples) is not int or not c.MIN_SAMPLES <= max_samples <= c.MAX_SAMPLES:
        raise ValueError(f"max_sequence_length must be a sample count in [{c.MIN_SAMPLES}, {c.MAX_SAMPLES}]")
    root = Path(request.model_dir)
    if quantization is not None:
        from . import quantization as quantization_module

        quantization_module.refuse_quantized_checkpoint(root)
    tokens = c.load_config(root)
    weights = load_weights(root)
    quant = None if quantization is None else quantization_module.quant_context(weights, quantization, c.BLOCKS)
    plan = build_engine(weights, max_samples, request.verbose, precision, quant)
    writer.set_header(family="data2vec_audio", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", {"max_samples": max_samples, "tokens": tokens})
