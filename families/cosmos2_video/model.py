# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the checkpoint's four fixed-profile components into TensorRT plans.

The build-time Transformers/Diffusers modules define the pinned model's graph.
ONNX carries those mathematical graphs into TensorRT; runtime execution needs
only the resulting plans, tokenizer and family-owned sampling parameters.
"""

import gc
import json
import tempfile
from pathlib import Path

import torch


from .graphs import Denoiser, Precision, TextEncoder, VideoDecoder, VideoEncoder
from .quantization import SUPPORTED, apply, load_activation_scales, onnx_translations, scale_key

# Precision of the four engines. Engine inputs and outputs stay float32 in both,
# so the runtime and runtime.json do not depend on the build precision.
PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}


def export_component(
    module,
    inputs,
    names,
    outputs,
    path,
    *,
    dynamo=False,
    dtype=torch.float32,
    quantized=False,
):
    """Retain external weights when an ONNX graph exceeds protobuf's 2 GB bound.

    ``module`` already holds its weights in ``dtype``; float inputs and outputs stay float32.
    A quantized denoiser lowers its FP8 custom ops to Q/DQ through the FX exporter.
    """
    module = module.eval()
    if dtype != torch.float32:
        module = Precision(module, dtype)
    options = dict(opset_version=18, dynamo=dynamo)
    if quantized:
        options = dict(opset_version=23, dynamo=True, custom_translation_table=onnx_translations())
    with torch.no_grad():
        torch.onnx.export(
            module,
            inputs,
            str(path),
            input_names=names,
            output_names=outputs,
            external_data=True,
            do_constant_folding=True,
            **options,
        )


def compile_component(
    module,
    inputs,
    names,
    outputs,
    verbose=False,
    *,
    dynamo=False,
    dtype=torch.float32,
    quantized=False,
):
    import tensorrt as trt

    with tempfile.TemporaryDirectory(prefix="cosmos2-onnx-") as directory:
        path = Path(directory) / "component.onnx"
        export_component(
            module,
            inputs,
            names,
            outputs,
            path,
            dynamo=dynamo,
            dtype=dtype,
            quantized=quantized,
        )
        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(str(path)):
            raise RuntimeError(
                "Cosmos Predict2 graph import failed: "
                + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            )
        config = builder.create_builder_config()
        config.builder_optimization_level = 3
        config.clear_flag(trt.BuilderFlag.TF32)
        if quantized:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        plan = builder.build_serialized_network(net, config)
        if plan is None:
            raise RuntimeError("Cosmos Predict2 TensorRT component build failed")
        return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("cosmos2_video does not support dynamic_kv_cache")
    if request.backend != "trt" or request.task != "initial_image_text_to_video":
        raise ValueError("Cosmos Predict2 requires TensorRT initial-image/text-to-video execution")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise NotImplementedError("Cosmos Predict2 builds bf16 (default) or fp32 engines")
    dtype = PRECISIONS[precision]
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.quantization not in (None, "none", *SUPPORTED)
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("Cosmos Predict2 initially supports one video on one device")
    quantized = request.quantization in SUPPORTED
    if quantized and precision != "bf16":
        raise NotImplementedError("Cosmos Predict2 quantization requires bf16 precision")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cosmos2_video does not support max_prefill_tokens")
    height = request.image_height or 128
    width = request.image_width or 128
    frames = request.video_num_frames or 5
    length = request.max_sequence_length or 64
    if height != 128 or width != 128 or frames != 5 or length != 64:
        raise NotImplementedError(
            "Initial Cosmos Predict2 profile is 128x128, five frames and 64 text tokens"
        )
    root = Path(request.model_dir)
    metadata = json.loads((root / "config.json").read_text())
    if metadata.get("model_size") != "2b":
        raise NotImplementedError("This Cosmos Predict2 path targets the 2B checkpoint")
    index = json.loads((root / "model_index.json").read_text())
    if index["_class_name"] != "Cosmos2VideoToWorldPipeline":
        raise ValueError("Expected the Cosmos Predict2 Video2World diffusers checkpoint")
    from transformers import T5EncoderModel
    from diffusers import (
        AutoencoderKLWan,
        CosmosTransformer3DModel,
        FlowMatchEulerDiscreteScheduler,
    )

    writer.set_header(family="cosmos2_video", task=request.task, backend=request.backend)
    text = TextEncoder(
        T5EncoderModel.from_pretrained(
            root / "text_encoder",
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
        )
    )
    writer.add_bytes(
        "text.plan",
        compile_component(
            text,
            (torch.ones(1, length, dtype=torch.int32), torch.ones(1, length, dtype=torch.int32)),
            ["input_ids", "attention_mask"],
            ["context"],
            request.verbose,
            dtype=dtype,
        ),
    )
    text_vocab_size = int(text.module.get_input_embeddings().weight.shape[0])
    del text
    gc.collect()
    vae = AutoencoderKLWan.from_pretrained(
        root / "vae", torch_dtype=dtype, local_files_only=True
    ).eval()
    writer.add_bytes(
        "vae_encoder.plan",
        compile_component(
            VideoEncoder(vae),
            (torch.zeros(1, 3, frames, height, width, dtype=torch.float32),),
            ["pixels"],
            ["mean", "std"],
            request.verbose,
            # In bf16 the legacy exporter's encoder graph returns non-finite
            # latents; the FX export matches PyTorch.
            dynamo=dtype != torch.float32,
            dtype=dtype,
        ),
    )
    latent_shape = (1, 16, 2, 16, 16)
    writer.add_bytes(
        "vae_decoder.plan",
        compile_component(
            VideoDecoder(vae),
            (torch.zeros(latent_shape, dtype=torch.float32),),
            ["latents"],
            ["video"],
            request.verbose,
            # The legacy exporter corrupts recurrent feature-cache reuse on
            # later frames. Export the complete causal decoder through FX.
            dynamo=True,
            dtype=dtype,
        ),
    )
    means, stds = vae.config.latents_mean, vae.config.latents_std
    del vae
    gc.collect()
    denoiser = CosmosTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=dtype, local_files_only=True
    ).eval()
    if quantized:
        # The bf16 weights of the transformer blocks are quantized here; the calibrated
        # activation scales come from the family (see quantization.py).
        scales = load_activation_scales(scale_key(denoiser.config))
        apply(denoiser.transformer_blocks, scales, request.quantization)
    writer.add_bytes(
        "denoiser.plan",
        compile_component(
            Denoiser(denoiser, height, width, 16),
            (
                torch.zeros(latent_shape, dtype=torch.float32),
                torch.ones(1, 1, 2, 1, 1, dtype=torch.float32),
                torch.zeros(1, length, 1024, dtype=torch.float32),
                torch.zeros(1, 1, 2, 16, 16, dtype=torch.float32),
            ),
            ["hidden_states", "timestep", "encoder_hidden_states", "condition_mask"],
            ["prediction"],
            request.verbose,
            dtype=dtype,
            quantized=quantized,
        ),
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    schedules = {}
    for steps in range(2, 33):
        scheduler.set_timesteps(sigmas=torch.linspace(0, 1, steps, dtype=torch.float64))
        sigmas = scheduler.sigmas.tolist()
        sigmas[-1] = sigmas[-2]
        schedules[str(steps)] = sigmas
    writer.add_bytes("tokenizer.json", (root / "tokenizer/tokenizer.json").read_bytes())
    writer.add_json(
        "runtime.json",
        dict(
            height=height,
            width=width,
            frames=frames,
            sequence_length=length,
            latent_shape=latent_shape,
            text_width=1024,
            text_vocab_size=text_vocab_size,
            fps=16,
            latents_mean=means,
            latents_std=stds,
            sigma_data=scheduler.config.sigma_data,
            sigma_max=scheduler.config.sigma_max,
            sigma_conditioning=0.0001,
            schedules=schedules,
        ),
    )
