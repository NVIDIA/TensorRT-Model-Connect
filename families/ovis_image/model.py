# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned Ovis-Image generation profile."""

import json
from pathlib import Path
import tempfile

from .quantization import SUPPORTED

# Precision of the three engines. Engine inputs and outputs stay float32 in both, so the
# runtime and runtime.json do not depend on the build precision.
PRECISIONS = ("bf16", "fp32")


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("ovis_image supports text_to_image")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("ovis_image builds backend=trt with precision bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ovis_image does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("ovis_image builds one image on one GPU")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, *SUPPORTED) or request.fp32_layers:
        raise NotImplementedError("ovis_image quantization is fp8, nvfp4 or none")
    if quantization and precision != "bf16":
        raise NotImplementedError("ovis_image quantizes the bf16 build")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("ovis_image accepts image generation requests")
    if request.max_sequence_length not in (None, 256):
        raise NotImplementedError("ovis_image builds the 256-token text profile")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("ovis_image builds the 512x512 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "OvisImagePipeline"
    ):
        raise ValueError("ovis_image requires OvisImagePipeline")
    import torch
    from diffusers import OvisImagePipeline, FlowMatchEulerDiscreteScheduler
    from diffusers.models.attention_processor import Attention, AttnProcessor
    from . import graph

    # bf16 is the published precision of the checkpoint; fp32 keeps the previous engines.
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    pipeline = OvisImagePipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=dtype
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    for module in pipeline.vae.modules():
        if isinstance(module, Attention):
            module.set_processor(AttnProcessor())
    if (
        pipeline.vae_scale_factor != 8
        or pipeline.transformer.config.in_channels != 64
        or pipeline.text_encoder.config.hidden_size != 2048
        or pipeline.vae.config.latent_channels != 16
        or pipeline.user_prompt_begin_id != 28
        or pipeline.tokenizer.padding_side != "right"
    ):
        raise NotImplementedError(
            "ovis_image requires the published Qwen3 and packed-latent geometry"
        )
    scheduler = pipeline.scheduler
    if (
        not isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        or not scheduler.config.use_dynamic_shifting
    ):
        raise NotImplementedError(
            "ovis_image requires the published dynamically shifted flow Euler scheduler"
        )
    translations = None
    if quantization:
        from . import quantization as quantize

        # The BF16 weights of the transformer blocks are quantized here; the calibrated
        # activation scales come from the family (see quantization.py).
        scales = quantize.load_activation_scales(quantize.scale_key(pipeline.transformer.config))
        quantize.apply(pipeline.transformer, scales, quantization)
        translations = quantize.onnx_translations()
    marker = "PROMPT_PLACEHOLDER"
    message = pipeline._get_messages(marker)[0]
    if message.count(marker) != 1:
        raise ValueError("ovis_image cannot derive the prompt template")
    prefix, suffix = message.split(marker)
    writer.set_header(family="ovis_image", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="ovis-image-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                graph.Precision(graph.TextGraph(pipeline.text_encoder), dtype),
                (torch.ones((1, 284), dtype=torch.int32), torch.ones((1, 284), dtype=torch.int32)),
                ("input_ids", "attention_mask"),
                "conditioning",
                root / "text",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.Precision(graph.DenoisingGraph(pipeline.transformer), dtype),
                (
                    torch.zeros((1, 16, 64, 64)),
                    torch.zeros((1, 256, 2048)),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "timestep"),
                "prediction",
                root / "denoiser",
                verbose=bool(request.verbose),
                translations=translations,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.Precision(graph.DecodeGraph(pipeline.vae), dtype),
                (torch.zeros((1, 16, 64, 64)),),
                ("latents",),
                "image",
                root / "decoder",
                verbose=bool(request.verbose),
            ),
        )
    writer.add_bytes("tokenizer.json", pipeline.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 512,
            "width": 512,
            "latent_channels": 16,
            "latent_side": 64,
            "text_tokens": 256,
            "text_width": 2048,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "schedules": graph.compile_schedules(scheduler),
        },
    )
