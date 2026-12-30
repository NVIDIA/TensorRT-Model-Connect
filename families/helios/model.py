# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the Helios base component graphs and build TensorRT plans."""

import gc
import json
import math
import struct
import tempfile
from dataclasses import asdict
from html.entities import html5
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata

from .profile import FRAME_COUNT, TASK, Profile
from .schedule import build_schedule
from .support import describe


# quantization.SUPPORTED; kept here so a build request is checked without importing torch.
QUANTIZATIONS = ("fp8", "nvfp4")


def _compile(
    module, args, inputs, outputs, section, output_dir, verbose, writer, translations=None
):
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
                custom_translation_table=translations,
            )
        _serialize(path, section, verbose, writer, detailed=translations is not None)


def _serialize(path, section, verbose, writer, detailed=False):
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
        if detailed:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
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
        if (
            field not in settings
            or type(settings[field]) is not type(value)
            or settings[field] != value
        ):
            raise ValueError(f"Unsupported Helios scheduler setting {field!r}")
    shift_defaults = {
        "base_image_seq_len": 256,
        "max_image_seq_len": 4096,
        "base_shift": 0.5,
        "max_shift": 1.15,
    }
    for field, value in shift_defaults.items():
        if field in settings and (
            type(settings[field]) is not type(value) or settings[field] != value
        ):
            raise ValueError(f"Unsupported Helios scheduler setting {field!r}")


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(actual, wanted) for actual, wanted in zip(value, expected, strict=True)
        )
    return value == expected


def _latent_stats(vae):
    def float32_values(name):
        values = vae.get(name)
        if (
            not isinstance(values, list)
            or len(values) != 16
            or any(type(value) not in (int, float) for value in values)
        ):
            raise ValueError("Invalid Helios VAE latent normalization")
        try:
            rounded = [struct.unpack("=f", struct.pack("=f", value))[0] for value in values]
        except (OverflowError, struct.error) as error:
            raise ValueError("Helios VAE latent normalization exceeds FP32 range") from error
        if not all(math.isfinite(value) for value in rounded):
            raise ValueError("Invalid Helios VAE latent normalization")
        return rounded

    mean = float32_values("latents_mean")
    std = float32_values("latents_std")
    if any(value <= 0 for value in std):
        raise ValueError("Helios VAE latent standard deviations must be positive in FP32")
    return mean, std


def _added_tokens(data):
    entries = data.get("added_tokens") if isinstance(data, dict) else None
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict)
        or not isinstance(entry.get("content"), str)
        or not entry["content"]
        for entry in entries
    ):
        raise ValueError("Invalid Helios added-token spellings")
    names = [entry["content"] for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate Helios added-token spellings")
    return sorted(names)


def _validated_components(root):
    from sentencepiece import SentencePieceProcessor

    def read_config(component):
        data = json.loads((root / component / "config.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid Helios {component} config")
        return data

    text = read_config("text_encoder")
    denoiser = read_config("transformer")
    vae = read_config("vae")
    geometry = (
        (text, {"d_model": 4096}),
        (
            denoiser,
            {
                "text_dim": 4096,
                "in_channels": 16,
                "out_channels": 16,
                "patch_size": [1, 2, 2],
                "has_multi_term_memory_patch": True,
            },
        ),
        (vae, {"z_dim": 16, "dim_mult": [1, 2, 4, 4], "temperal_downsample": [False, True, True]}),
    )
    for component, expected in geometry:
        for field, value in expected.items():
            if not _matches(component.get(field), value):
                raise ValueError(f"Helios checkpoint geometry disagrees on {field!r}")
    mean, std = _latent_stats(vae)

    tokenizer_dir = root / "tokenizer"
    token_bytes = (tokenizer_dir / "spiece.model").read_bytes()
    tokenizer = SentencePieceProcessor(model_proto=token_bytes)
    vocab_size = text.get("vocab_size")
    if (
        type(vocab_size) is not int
        or not 1 <= vocab_size <= 2**31 - 1
        or tokenizer.get_piece_size() > vocab_size
        or tokenizer.pad_id() != 0
        or tokenizer.eos_id() != 1
    ):
        raise ValueError("Helios tokenizer is incompatible with its text encoder")
    tokenizer_json = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = _added_tokens(tokenizer_json)
    return vocab_size, mean, std, token_bytes, added


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("helios does not support dynamic_kv_cache")
    if (
        request.task != TASK
        or request.backend != "trt"
        or request.precision != "bf16"
        or request.quantization not in (None, "none", *QUANTIZATIONS)
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Helios supports BF16 continuation on one TensorRT device, batch one")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.video_num_frames not in (None, FRAME_COUNT):
        raise ValueError("Helios builds exactly 33 future frames")
    profile = Profile(
        height=384 if request.image_height is None else request.image_height,
        width=640 if request.image_width is None else request.image_width,
        text_length=512 if request.max_sequence_length is None else request.max_sequence_length,
    )
    output_dir, verbose = request.output_path.parent, request.verbose
    root = request.model_dir
    if describe(load_model_metadata(root)) is None:
        raise ValueError("Helios requires the base Diffusers pipeline components")
    _validate_scheduler(root)
    vocab_size, latent_mean, latent_std, token_bytes, added = _validated_components(root)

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
    translations = None
    if quantization is not None:
        from .quantization import apply, load_activation_scales, onnx_translations, scale_key

        # The BF16 weights of the transformer blocks are quantized here; the calibrated
        # activation scales come from the family (see quantization.py).
        apply(
            transformer.blocks,
            load_activation_scales(scale_key(transformer.config)),
            quantization,
        )
        translations = onnx_translations()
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
        translations,
    )
    writer.add_bytes("spiece.model", token_bytes)
    writer.add_json(
        "runtime.json",
        {
            **asdict(profile),
            "vocab_size": vocab_size,
            "added_tokens": added,
            "html_entities": sorted(html5),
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
