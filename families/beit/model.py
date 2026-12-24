# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a DiT Base RVL-CDIP classification bundle (fp16 by default, or fp32)."""

from pathlib import Path

from .checkpoint import load_weights
from .config import CHECKPOINT_ID, IMAGE_SIZE, load_config

# Encoder work type per build precision. fp16 keeps float32 engine I/O, a float32
# patch convolution, float32 layer-norm statistics and a float32 head. The largest
# activation on 800 RVL-CDIP documents (the residual stream, 3.0e+03) is 22x below
# the fp16 limit.
_WORK_DTYPES = {"fp16": "float16", "fp32": "float32"}


def build(request, writer) -> None:
    if request.task != "image_to_class_scores":
        raise ValueError("BEiT requires task=image_to_class_scores")
    if request.backend != "trt":
        raise ValueError("BEiT requires backend=trt")
    if request.precision not in _WORK_DTYPES:
        raise ValueError("BEiT supports fp16 or fp32")
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError(f"BEiT supports quantization fp8 or none, got {request.quantization!r}")
    if request.quantization == "fp8" and request.precision != "fp16":
        # FP8 inside the fp32 graph is slower than plain fp16, so FP8 uses the fp16 graph.
        raise ValueError("BEiT quantization=fp8 requires precision=fp16")
    if request.fp32_layers or request.graph_transform is not None:
        raise ValueError("BEiT has a fixed graph per precision")
    if request.max_batch_size != 1:
        raise ValueError("BEiT supports one image per request")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("BEiT does not support parallel builds")
    if request.image_height not in (None, IMAGE_SIZE) or request.image_width not in (
        None,
        IMAGE_SIZE,
    ):
        raise ValueError(f"BEiT requires {IMAGE_SIZE} by {IMAGE_SIZE} model inputs")
    if request.dynamic_kv_cache:
        raise NotImplementedError("beit does not support dynamic_kv_cache")
    if (
        request.max_sequence_length not in (None, 1)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("BEiT requires a static image-only build")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("beit does not support max_prefill_tokens")

    import numpy as np

    from .graph import build_engine

    directory = Path(request.model_dir)
    quant = None
    if request.quantization == "fp8":
        from .quantization import check_not_quantized

        check_not_quantized(directory)
    config = load_config(directory)
    weights = load_weights(directory, config)
    if request.quantization == "fp8":
        from .quantization import quantize

        quant = quantize(weights, "fp8")
    dtype = np.float16 if _WORK_DTYPES[request.precision] == "float16" else np.float32
    plan = build_engine(config, weights, request.verbose, dtype, quant)
    writer.set_header(family="beit", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {"image_size": IMAGE_SIZE, "labels": list(config.labels), "vocabulary_id": CHECKPOINT_ID},
    )
