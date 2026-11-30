# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the Transformers-format NeuCodec token decoder as one FP32 engine."""

import json
from pathlib import Path

import numpy as np

from .config import expected_weights, parse_config


def load_weights(directory, config):
    from safetensors import safe_open

    directory = Path(directory)
    expected = expected_weights(config)
    index = directory / "model.safetensors.index.json"
    mapping = None
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict):
            raise ValueError("NeuCodec safetensors index must contain a weight_map object")
        decoder_names = {
            name
            for name in mapping
            if name.startswith(("acoustic_decoder.", "quantizer.project_out."))
        }
        if decoder_names != set(expected):
            raise ValueError("NeuCodec shard index does not declare the exact decoder tensors")
        files = set()
        for name, filename in mapping.items():
            if name.startswith(("acoustic_decoder.", "quantizer.project_out.")):
                if not isinstance(filename, str):
                    raise ValueError("NeuCodec shard filename must be a string")
                source = directory / filename
                if (
                    source.resolve().parent != directory.resolve()
                    or source.suffix != ".safetensors"
                ):
                    raise ValueError(
                        "NeuCodec weight shards must be safetensors files in the checkpoint directory"
                    )
                files.add(source)
    else:
        files = {directory / "model.safetensors"}
    weights = {}
    for source in sorted(files):
        with safe_open(str(source), framework="np") as handle:
            for name in handle.keys():
                if not name.startswith(("acoustic_decoder.", "quantizer.project_out.")):
                    continue
                if name not in expected or name in weights:
                    raise ValueError(f"Unexpected or duplicate NeuCodec decoder tensor: {name}")
                if mapping is not None and mapping.get(name) != source.name:
                    raise ValueError(f"NeuCodec tensor is stored outside its indexed shard: {name}")
                tensor = handle.get_tensor(name)
                if (
                    tensor.shape != expected[name]
                    or tensor.dtype != np.float32
                    or not np.isfinite(tensor).all()
                ):
                    raise ValueError(
                        f"NeuCodec tensor must be finite float32 with shape {expected[name]}: {name}"
                    )
                weights[name] = np.ascontiguousarray(tensor)
    if set(weights) != set(expected):
        raise ValueError(
            f"Missing NeuCodec decoder tensors: {sorted(set(expected) - set(weights))}"
        )
    return weights


def validate_request(
    *,
    task,
    backend,
    precision,
    tensor_parallel_size,
    context_parallel_size,
    max_batch_size,
    quantization,
    fp32_layers,
    dynamic_kv_cache,
    image_height,
    image_width,
    video_num_frames,
    mtp_seq_len,
    max_sequence_length,
):
    if task != "audio_codebook_tokens_to_audio" or backend != "trt":
        raise ValueError("NeuCodec requires audio_codebook_tokens_to_audio with backend=trt")
    if (
        precision != "fp32"
        or tensor_parallel_size != 1
        or context_parallel_size != 1
        or max_batch_size != 1
        or quantization not in (None, "none")
        or fp32_layers
        or dynamic_kv_cache
        or image_height is not None
        or image_width is not None
        or video_num_frames is not None
        or mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "NeuCodec supports unquantized FP32, batch-one, single-GPU token decoding only"
        )
    frames = max_sequence_length
    if frames is None:
        frames = 50
    if type(frames) is not int or not 1 <= frames <= 250:
        raise ValueError("NeuCodec requires 1 to 250 codec frames")
    return frames


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("neucodec does not support dynamic_kv_cache")
    frames = validate_request(
        task=request.task,
        backend=request.backend,
        precision=request.precision,
        tensor_parallel_size=request.tensor_parallel_size,
        context_parallel_size=request.context_parallel_size,
        max_batch_size=request.max_batch_size,
        quantization=request.quantization,
        fp32_layers=request.fp32_layers,
        dynamic_kv_cache=request.dynamic_kv_cache,
        image_height=request.image_height,
        image_width=request.image_width,
        video_num_frames=request.video_num_frames,
        mtp_seq_len=request.mtp_seq_len,
        max_sequence_length=request.max_sequence_length,
    )
    directory = Path(request.model_dir)
    config = parse_config(json.loads((directory / "config.json").read_text(encoding="utf-8")))
    if frames > config.max_frames:
        raise ValueError("NeuCodec codec frames exceed the checkpoint position limit")
    weights = load_weights(directory, config)
    import tensorrt as trt

    from .graph import decoder_graph

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    decoder_graph(network, weights, config, frames)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("NeuCodec decoder engine build failed")
    writer.set_header(family="neucodec", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", bytes(plan))
    writer.add_json(
        "runtime.json",
        {
            "frames": frames,
            "codebooks": 1,
            "vocabulary_size": config.vocabulary,
            "samples": frames * config.hop,
            "sample_rate": config.sample_rate,
        },
    )
