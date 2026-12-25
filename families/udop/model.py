# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build single-document UDOP-large bundles from local safetensors checkpoints.

With ``--quantization fp8`` (bf16 builds only) the projections named by
``quantization.py`` run as FP8 W8A8."""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import graph as g
from .checkpoint import check_tokenizer, check_weight_header
from .config import check_config

_TASK = "images_text_to_text"


class _Weights:
    def __init__(self, path):
        self._tensors = load_file(path)
        self._read = set()

    def __call__(self, name, shape):
        tensor = self._tensors[name]
        if tensor.dtype != np.float32 or tensor.shape != shape:
            raise ValueError(f"UDOP tensor {name} must be FP32 with shape {shape}")
        self._read.add(name)
        return tensor

    def names(self):
        return self._tensors.keys()

    def check_used(self):
        # The reference initializes these decoder entries but never executes
        # the decoder layout bias modules.
        ignored = {
            f"decoder.relative_bias.biases.{index}.relative_attention_bias.weight"
            for index in (1, 2)
        }
        unused = self._tensors.keys() - self._read - ignored
        if unused:
            raise ValueError(f"unknown UDOP weights: {sorted(unused)!r}")


def build(request, writer):
    if (request.task, request.backend) != (_TASK, "trt") or request.precision not in g.WORK_TYPES:
        raise ValueError("UDOP builds bf16 or FP32 TensorRT engines for images_text_to_text")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("UDOP builds for one document and one device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("udop does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("udop does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "UDOP supports no quantization other than FP8, and no mixed precision, video, or MTP"
        )
    if request.quantization == "fp8" and request.precision != "bf16":
        raise NotImplementedError("UDOP FP8 quantization needs the bf16 build (--precision bf16)")
    if not all(
        size in (None, g.IMAGE_SIZE) for size in (request.image_width, request.image_height)
    ):
        raise ValueError("UDOP uses a 224-by-224 encoder image")
    if request.graph_transform is not None:
        raise ValueError("UDOP does not support a graph transform")
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = 64
    if type(capacity) is not int or not 1 <= capacity <= g.MAX_DECODE_CAPACITY:
        raise ValueError("UDOP decode capacity must be an integer in [1, 512]")
    directory = Path(request.model_dir)
    check_config(directory)

    from transformers import UdopTokenizer

    tokenizer = UdopTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer_data = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    check_tokenizer(tokenizer_data)
    weight_file = directory / "model.safetensors"
    check_weight_header(weight_file)
    weights = _Weights(weight_file)
    fp8 = None
    if request.quantization == "fp8":
        from . import quantization

        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        quantization.reject_quantized_checkpoint(directory, config, weights.names())
        fp8 = quantization.gemm_input_scales(g.LAYERS, quantization.load_activation_scales(config))
    encoder = g.build_encoder(weights, request.verbose, request.precision, fp8)
    decoder = g.build_decoder(weights, capacity, request.verbose, request.precision, fp8)
    weights.check_used()

    writer.set_header(family="udop", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", {"decode_capacity": capacity})
    writer.add_bytes("encoder.plan", encoder)
    writer.add_bytes("decoder.plan", decoder)
    writer.add_bytes("tokenizer.json", tokenizer_data)
