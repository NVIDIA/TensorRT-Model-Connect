# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the UniSpeech-SAT waveform-to-x-vector TensorRT bundle."""

import json
from pathlib import Path
import tempfile

from .graph import PRECISIONS, export_embedding_graph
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


def _build_plan(checkpoint, directory, verbose, precision="fp32", quant=None):
    import tensorrt as trt

    graph_path = directory / "xvector.onnx"
    if quant is None:
        export_embedding_graph(checkpoint, graph_path, OPT_SAMPLES, precision)
    else:
        from .quantization import ONNX_OPSET

        export_embedding_graph(checkpoint, graph_path, OPT_SAMPLES, precision, ONNX_OPSET)
        quant.quantize_graph(graph_path)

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
    if quant is not None:
        # Keep layer names for kernel inspection; the dual-GEMM route is turned off for FP8.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if "peep:match_dual_gemm" in getattr(config, "all_build_routes", ""):
            config.build_route = "-peep:match_dual_gemm=off"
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
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("UniSpeech-SAT requires the TensorRT backend with fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("unispeech_sat does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("UniSpeech-SAT supports one utterance on one GPU")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(
            f"unispeech_sat supports quantization fp8 or none, not {quantization}"
        )
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("unispeech_sat quantization=fp8 builds on the fp16 graph")

    checkpoint = Path(request.model_dir)
    _check_config(checkpoint)
    quant = None
    if quantization is not None:
        from . import quantization as quantization_module

        quantization_module.refuse_quantized_checkpoint(checkpoint)
        state = quantization_module.load_state(checkpoint)
        quant = quantization_module.quant_context(state, quantization)
    with tempfile.TemporaryDirectory(prefix="trtmc-unispeech-sat-") as directory:
        engine = _build_plan(checkpoint, Path(directory), bool(request.verbose), precision, quant)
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
