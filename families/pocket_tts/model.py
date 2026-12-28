# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a batch-one Pocket TTS bundle from the MLX checkpoint."""

import io
import json
from pathlib import Path

from .support import TOKENIZER_ID, TOKENIZER_REVISION, validate_config

# Allow two text pieces and the full 37-frame budget of a one-word prompt.
_MIN_SEQUENCE = 164
_MAX_SEQUENCE = 1024
_MAX_AUDIO_FRAMES = 256
# FlowLM and Mimi plans run in this work type; flow sampling and engine I/O stay float32.
_PRECISIONS = ("fp16", "fp32")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Pocket TTS configuration key: {key}")
        result[key] = value
    return result


def _validate_tokenizer(tokenizer):
    from sentencepiece import SentencePieceProcessor

    try:
        processor = SentencePieceProcessor(model_proto=tokenizer)
    except RuntimeError as error:
        raise ValueError("Pocket TTS tokenizer is malformed") from error
    if processor.vocab_size() != 4000:
        raise ValueError("Pocket TTS requires the 4,000-piece English tokenizer")


def _tokenizer_bytes(model_dir):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    local = model_dir / "tokenizer.model"
    local_bytes = local.read_bytes() if local.is_file() else None
    if local_bytes is not None:
        _validate_tokenizer(local_bytes)

    arguments = (TOKENIZER_ID, "tokenizer.model")
    try:
        path = hf_hub_download(*arguments, revision=TOKENIZER_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        try:
            path = hf_hub_download(*arguments, revision=TOKENIZER_REVISION)
        except LocalEntryNotFoundError:
            if local_bytes is not None:
                return local_bytes
            raise
    tokenizer = Path(path).read_bytes()
    if local_bytes is None:
        _validate_tokenizer(tokenizer)
    elif local_bytes != tokenizer:
        raise ValueError("Pocket TTS local file does not match the pinned tokenizer")
    return tokenizer


def _engine(module, inputs, input_names, outputs, axes, bounds, verbose):
    import tensorrt as trt
    import torch

    graph = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            module.eval(),
            inputs,
            graph,
            input_names=input_names,
            output_names=outputs,
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph.getvalue()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Pocket TTS ONNX parse failed for {outputs}:\n{errors}")
    for count, get_tensor, names in (
        (network.num_inputs, network.get_input, input_names),
        (network.num_outputs, network.get_output, outputs),
    ):
        tensors = [get_tensor(index) for index in range(count)]
        if [tensor.name for tensor in tensors] != names or any(
            tensor.dtype != trt.float32 for tensor in tensors
        ):
            raise RuntimeError(f"Pocket TTS graph bindings do not match the FP32 contract: {names}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if bounds:
        profile = builder.create_optimization_profile()
        for name, shapes in bounds.items():
            if profile.set_shape(name, *shapes) is False:
                raise RuntimeError(f"Pocket TTS rejected the profile shape for {name}")
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("Pocket TTS could not register the optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"Pocket TTS TensorRT build failed for {outputs}")
    return bytes(plan)


def build(request, writer):
    if (
        request.task,
        request.backend,
    ) != ("text_to_speech", "trt") or request.precision not in _PRECISIONS:
        raise ValueError("Pocket TTS requires text_to_speech, the trt backend and fp16 or FP32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Pocket TTS requires batch-one, single-device execution")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("Pocket TTS does not support precision overrides or quantization")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pocket_tts does not support dynamic_kv_cache")
    if any(
        value is not None
        for value in (
            request.graph_transform,
            request.mtp_seq_len,
            request.image_height,
            request.image_width,
            request.video_num_frames,
        )
    ):
        raise ValueError("Pocket TTS received an unsupported build option")
    maximum = _MAX_SEQUENCE if request.max_sequence_length is None else request.max_sequence_length
    if type(maximum) is not int or not _MIN_SEQUENCE <= maximum <= _MAX_SEQUENCE:
        raise ValueError(
            f"Pocket TTS sequence length must be an integer in [{_MIN_SEQUENCE}, {_MAX_SEQUENCE}]"
        )
    root = Path(request.model_dir)
    config = json.loads(
        (root / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    validate_config(config)

    import torch
    from .graphs import Backbone, Codec, Flow
    from .weights import load_weights

    work_dtype = torch.float16 if request.precision == "fp16" else torch.float32
    tokenizer = _tokenizer_bytes(root)
    weights, voice = load_weights(root)
    assets = weights.pop("assets")
    projection = weights["flow"]["flow_lm.input_linear.weight"]
    bos = assets["flow_lm.bos_emb"] @ projection.T
    max_audio_frames = min(_MAX_AUDIO_FRAMES, maximum - voice.shape[1] - 1)
    writer.set_header(family="pocket_tts", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "tensor_parallel_size": 1,
            "max_sequence_length": maximum,
            "max_audio_frames": max_audio_frames,
        },
    )
    writer.add_bytes("tokenizer.model", tokenizer)
    for name, value in {
        "text.embed": assets["flow_lm.conditioner.embed.weight"],
        "voice.embed": voice,
        "bos.embed": bos,
    }.items():
        writer.add_bytes(name, value.contiguous().numpy().astype("<f4", copy=False).tobytes())
    writer.add_bytes(
        "backbone.plan",
        _engine(
            Backbone(weights.pop("backbone"), work_dtype),
            (torch.zeros(1, 128, 1024),),
            ["embeddings"],
            ["condition", "eos"],
            {"embeddings": {1: "sequence"}},
            {"embeddings": ((1, 127, 1024), (1, min(192, maximum), 1024), (1, maximum, 1024))},
            request.verbose,
        ),
    )
    writer.add_bytes(
        "flow.plan",
        _engine(
            Flow(weights.pop("flow")),
            (torch.zeros(1, 32), torch.zeros(1, 1024)),
            ["noise", "condition"],
            ["latent", "next_embedding"],
            {},
            {},
            request.verbose,
        ),
    )
    writer.add_bytes(
        "codec.plan",
        _engine(
            Codec(weights.pop("codec"), work_dtype),
            (torch.zeros(1, min(8, max_audio_frames), 32),),
            ["latents"],
            ["pcm"],
            {"latents": {1: "frames"}, "pcm": {2: "samples"}},
            {
                "latents": (
                    (1, 1, 32),
                    (1, min(32, max_audio_frames), 32),
                    (1, max_audio_frames, 32),
                )
            },
            request.verbose,
        ),
    )
