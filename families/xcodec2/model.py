# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the original HKUST X-Codec2 checkpoint's native decode plan."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .support import TASK

MAX_FRAMES = 256


def build(request, writer):
    if (request.task, request.backend, request.precision) != (TASK, "trt", "fp32"):
        raise ValueError("X-Codec2 requires FP32 codec token decoding on TensorRT")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("X-Codec2 supports one clip without sharding")
    if request.dynamic_kv_cache:
        raise NotImplementedError("xcodec2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("xcodec2 does not support max_prefill_tokens")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("X-Codec2 does not accept image, KV-cache or quantization options")
    frames = MAX_FRAMES if request.max_sequence_length is None else request.max_sequence_length
    if type(frames) is not int or not 1 <= frames <= MAX_FRAMES:
        raise ValueError("X-Codec2 requires a fixed profile of 1 to 256 codec frames")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if (
        config.get("model_type") != "xcodec2"
        or config.get("architectures") != ["XCodec2Model"]
        or config.get("use_vocos") is not True
        or config.get("codec_decoder_hidden_size") != 1024
        or config.get("semantic_hidden_size") != 1024
    ):
        raise ValueError("X-Codec2 requires the original 1024-channel HKUST Vocos decoder")

    import tensorrt as trt
    import torch

    from .decoder import Decoder

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    with TemporaryDirectory(prefix="trtmc-xcodec2-") as directory:
        onnx_path = Path(directory) / "decoder.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                Decoder(root / "model.safetensors").eval(),
                (torch.zeros((1, frames), dtype=torch.int32),),
                onnx_path,
                input_names=["codes"],
                output_names=["waveform"],
                opset_version=18,
                dynamo=False,
            )
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"Could not parse the X-Codec2 decoder graph\n{errors}")
        settings = builder.create_builder_config()
        settings.builder_optimization_level = 3
        settings.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Could not build the X-Codec2 decoder plan")
    writer.set_header(family="xcodec2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_json("runtime.json", {"schema_version": 1, "frames": frames})
