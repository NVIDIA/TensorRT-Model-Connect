# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the UniSpeech-SAT waveform-to-x-vector TensorRT bundle."""

import json
from pathlib import Path
import tempfile

from .graph import export_embedding_graph
from .support import ARCHITECTURE, TASK


SAMPLE_RATE = 16000
MIN_SAMPLES = 8000
OPT_SAMPLES = 48000
MAX_SAMPLES = 160000
EMBEDDING_DIM = 512


def _check_config(directory):
    model = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    expected = {
        "model_type": "unispeech-sat",
        "architectures": [ARCHITECTURE],
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "feat_extract_norm": "group",
        "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
        "conv_stride": [5, 2, 2, 2, 2, 2, 2],
        "tdnn_kernel": [5, 3, 3, 1, 1],
        "tdnn_dilation": [1, 2, 3, 1, 1],
        "tdnn_dim": [512, 512, 512, 512, 1500],
        "xvector_output_dim": EMBEDDING_DIM,
        "use_weighted_layer_sum": True,
    }
    for field, value in expected.items():
        if model.get(field) != value:
            raise ValueError(f"unsupported UniSpeech-SAT checkpoint field {field}")
    if processor.get("sampling_rate") != SAMPLE_RATE or processor.get("do_normalize") is not False:
        raise ValueError("UniSpeech-SAT requires 16 kHz waveform input without normalization")


def _build_plan(checkpoint, directory, verbose):
    import tensorrt as trt

    graph_path = directory / "xvector.onnx"
    export_embedding_graph(checkpoint, graph_path, OPT_SAMPLES)

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(graph_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"UniSpeech-SAT graph import failed\n{errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    profile.set_shape("waveform", (1, MIN_SAMPLES), (1, OPT_SAMPLES), (1, MAX_SAMPLES))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("UniSpeech-SAT TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != TASK:
        raise ValueError(f"UniSpeech-SAT requires the {TASK} task")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("UniSpeech-SAT requires the FP32 TensorRT backend")
    if request.dynamic_kv_cache:
        raise NotImplementedError("unispeech_sat does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("unispeech_sat does not support max_prefill_tokens")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("UniSpeech-SAT supports one unquantized utterance on one GPU")

    checkpoint = Path(request.model_dir)
    _check_config(checkpoint)
    with tempfile.TemporaryDirectory(prefix="trtmc-unispeech-sat-") as directory:
        engine = _build_plan(checkpoint, Path(directory), bool(request.verbose))
    writer.set_header(family="unispeech_sat", task=request.task, backend=request.backend)
    writer.add_bytes("speaker.plan", engine)
    writer.add_json(
        "runtime.json",
        {
            "sample_rate": SAMPLE_RATE,
            "min_samples": MIN_SAMPLES,
            "max_samples": MAX_SAMPLES,
            "embedding_dim": EMBEDDING_DIM,
        },
    )
