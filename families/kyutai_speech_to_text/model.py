# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Mimi encoder and Kyutai autoregressive decoder."""

from collections import defaultdict
from pathlib import Path

from .config import MAX_FRAMES, read_json, tokenizer_pieces, validate_checkpoint


def load_weights(root, required):
    import numpy as np
    from safetensors import safe_open

    weight_map = read_json(root / "model.safetensors.index.json")["weight_map"]
    files = defaultdict(list)
    for key in required:
        name = weight_map.get(key)
        if name not in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            raise ValueError(f"Kyutai tensor {key} has no supported checkpoint shard")
        files[name].append(key)

    weights = {}
    for name, keys in files.items():
        with safe_open(root / name, framework="pt", device="cpu") as source:
            for key in keys:
                tensor = source.get_slice(key)
                if tuple(tensor.get_shape()) != required[key] or tensor.get_dtype() not in ("BF16", "F32"):
                    raise ValueError(f"Kyutai tensor {key} must have shape {required[key]} and dtype BF16 or FP32")
                values = source.get_tensor(key).float().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"Kyutai tensor {key} has a nonfinite value")
                weights[key] = values
    return weights


def build(request, writer):
    if (request.task, request.backend) != ("speech_transcription", "trt"):
        raise ValueError("Kyutai requires the speech_transcription task and the TRT backend")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError("Kyutai supports bf16 and fp32 precision")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kyutai_speech_to_text does not support dynamic_kv_cache")
    for field, value, default in (
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("max_batch_size", request.max_batch_size, 1),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("image_width", request.image_width, None),
        ("image_height", request.image_height, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"Kyutai does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("Kyutai supports quantization none or fp8")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise ValueError("Kyutai FP8 builds require bf16 precision")
    frames = request.max_sequence_length
    frames = MAX_FRAMES if frames is None else frames
    if type(frames) is not int or not 57 <= frames <= MAX_FRAMES:
        raise ValueError(f"Kyutai requires 57 to {MAX_FRAMES} frames including silence")

    root = Path(request.model_dir)
    validate_checkpoint(root)
    pieces = tokenizer_pieces(root / "tokenizer.json")

    from .decoder import build_decoder, decoder_weights
    from .mimi import build_mimi, mimi_weights

    writer.set_header(family="kyutai_speech_to_text", task=request.task, backend=request.backend)
    writer.add_bytes("mimi.plan", build_mimi(load_weights(root, mimi_weights()), frames, request.verbose))
    weights = load_weights(root, decoder_weights())
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(weights, read_json(root / "config.json"), request.quantization)
    # The Mimi encoder stays FP32 in every precision: its codes are discrete choices.
    decoder = build_decoder(weights, frames, request.verbose, request.precision, quant)
    writer.add_bytes("decoder.plan", decoder)
    writer.add_json("runtime.json", {"version": 1, "frames": frames, "pieces": pieces})
