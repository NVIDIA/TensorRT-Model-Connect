# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the Helios base component graphs and build TensorRT plans."""

import gc
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata

from .profile import FRAME_COUNT, TASK, Profile
from .schedule import build_schedule
from .support import describe


def _compile(module, args, inputs, outputs, section, output_dir, verbose, writer):
    import torch

    # Large weight tensors stay external to the ONNX protobuf. Store them beside
    # the bundle so export is independent of the system temporary-directory size.
    with tempfile.TemporaryDirectory(prefix="helios-onnx-", dir=output_dir) as tmp:
        path = Path(tmp) / "component.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                args,
                str(path),
                input_names=inputs,
                output_names=outputs,
                opset_version=23,
                dynamo=True,
                external_data=True,
            )
        _serialize(path, section, verbose, writer)


def _serialize(path, section, verbose, writer):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    config = plan = None
    try:
        if not parser.parse_from_file(str(path)):
            errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
            raise RuntimeError(f"Helios could not import {section}:\n{errors}")
        config = builder.create_builder_config()
        config.builder_optimization_level = 3
        config.clear_flag(trt.BuilderFlag.TF32)
        workspace_gib = {
            "text.plan": 8,
            "video_encoder.plan": 24,
            "video_decoder.plan": 24,
            "denoiser.plan": 48,
        }[section]
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"Helios could not build {section}")
        writer.add_bytes(section, memoryview(plan))
    finally:
        # External ONNX tensors can remain mapped while the parser or network lives.
        del plan, config, parser, network, builder


def _validate_scheduler(root):
    settings = json.loads(
        (root / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8")
    )
    expected = {
        "_class_name": "HeliosScheduler",
        "disable_corrector": [],
        "lower_order_final": True,
        "num_train_timesteps": 1000,
        "predict_x0": True,
        "prediction_type": "flow_prediction",
        "scheduler_type": "unipc",
        "shift": 1.0,
        "solver_order": 2,
        "solver_p": None,
        "solver_type": "bh2",
        "stages": 1,
        "thresholding": False,
        "time_shift_type": "exponential",
        "use_dynamic_shifting": True,
        "use_flow_sigmas": True,
    }
    for field, value in expected.items():
        if field not in settings or settings[field] != value:
            raise ValueError(f"Unsupported Helios scheduler setting {field!r}")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("helios does not support dynamic_kv_cache")
    if (
        request.task != TASK
        or request.backend != "trt"
        or request.precision != "bf16"
        or request.quantization not in (None, "none")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Helios supports BF16 continuation on one TensorRT device, batch one")
    if request.video_num_frames not in (None, FRAME_COUNT):
        raise ValueError("Helios builds exactly 33 future frames")
    profile = Profile(
        height=request.image_height or 384,
        width=request.image_width or 640,
        text_length=request.max_sequence_length or 512,
    )
    output_dir, verbose = request.output_path.parent, request.verbose
    root = request.model_dir
    if describe(load_model_metadata(root)) is None:
        raise ValueError("Helios requires the base Diffusers pipeline components")
    _validate_scheduler(root)

    import torch
    from diffusers import AutoencoderKLWan, HeliosTransformer3DModel
    from transformers import UMT5EncoderModel

    from .graphs import DenoiserGraph, TextGraph, VideoDecoderGraph, VideoEncoderGraph

    writer.set_header(family="helios", task=request.task, backend=request.backend)
    text = UMT5EncoderModel.from_pretrained(
        root / "text_encoder",
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    )
    vocab_size = text.config.vocab_size
    text_length = profile.text_length
    _compile(
        TextGraph(text),
        (
            torch.ones(1, text_length, dtype=torch.int32),
            torch.ones(1, text_length, dtype=torch.int32),
        ),
        ["input_ids", "attention_mask"],
        ["context"],
        "text.plan",
        output_dir,
        verbose,
        writer,
    )
    del text
    gc.collect()

    vae = AutoencoderKLWan.from_pretrained(
        root / "vae", torch_dtype=torch.float32, local_files_only=True
    )
    latent_mean = vae.config.latents_mean
    latent_std = vae.config.latents_std
    _compile(
        VideoEncoderGraph(vae),
        (torch.zeros(profile.pixel_shape),),
        ["pixels"],
        ["mean", "std"],
        "video_encoder.plan",
        output_dir,
        verbose,
        writer,
    )
    _compile(
        VideoDecoderGraph(vae),
        (torch.zeros(profile.latent_shape),),
        ["latents"],
        ["video"],
        "video_decoder.plan",
        output_dir,
        verbose,
        writer,
    )
    del vae
    gc.collect()

    transformer = HeliosTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    batch, channels, _, height, width = profile.latent_shape
    _compile(
        DenoiserGraph(transformer),
        (
            torch.zeros(profile.latent_shape),
            torch.zeros(batch),
            torch.zeros(batch, profile.text_length, 4096),
            torch.zeros(batch, channels, 2, height, width),
            torch.zeros(batch, channels, 2, height, width),
            torch.zeros(batch, channels, 16, height, width),
        ),
        ["latents", "timestep", "context", "short", "mid", "long"],
        ["prediction"],
        "denoiser.plan",
        output_dir,
        verbose,
        writer,
    )
    writer.add_bytes("spiece.model", (root / "tokenizer" / "spiece.model").read_bytes())
    writer.add_json(
        "runtime.json",
        {
            **asdict(profile),
            "vocab_size": vocab_size,
            "latent_mean": latent_mean,
            "latent_std": latent_std,
            "schedules": {
                str(steps): [
                    asdict(step) for step in build_schedule(steps, profile.height, profile.width)
                ]
                for steps in range(1, 101)
            },
        },
    )
