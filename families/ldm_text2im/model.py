# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build BERT, conditional denoising, and VAE decoding engines for LDM text-to-image."""

import json
from pathlib import Path
import tempfile

from . import graph
from . import quantization as quantization_module

# Precision of the three component engines; their inputs and outputs stay FP32.
PRECISIONS = ("fp16", "fp32")


def validate_scheduler(config):
    if (config.prediction_type != "epsilon" or config.clip_sample or config.thresholding
            or not config.set_alpha_to_one or config.timestep_spacing != "leading"):
        raise NotImplementedError("ldm_text2im implements the published deterministic DDIM schedule")


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("ldm_text2im supports text_to_image")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("ldm_text2im builds backend=trt with precision=fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ldm_text2im does not support dynamic_kv_cache")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("ldm_text2im builds one image on one GPU")
    quantization = request.quantization or "none"
    if quantization not in ("none", *quantization_module.SUPPORTED_QUANTIZATIONS):
        raise NotImplementedError(
            f"ldm_text2im supports quantization none or fp8, got {quantization!r}")
    if quantization != "none" and precision != "fp16":
        raise NotImplementedError(
            f"ldm_text2im {quantization} quantization requires precision=fp16")
    if request.fp32_layers:
        raise NotImplementedError("ldm_text2im does not take fp32_layers")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("ldm_text2im does not take video or speculative text requests")
    if request.max_sequence_length not in (None, 77):
        raise NotImplementedError("ldm_text2im requires the published 77-token context")
    if request.image_height not in (None, 256) or request.image_width not in (None, 256):
        raise NotImplementedError("ldm_text2im builds the checkpoint's 256x256 image profile")
    directory = Path(request.model_dir)
    index = json.loads((directory / "model_index.json").read_text())
    if index.get("_class_name") != "LDMTextToImagePipeline":
        raise ValueError("ldm_text2im requires LDMTextToImagePipeline")
    scales = None
    if quantization != "none":
        # Refuse an uncalibrated UNet config before any weight is read.
        unet_config = json.loads((directory / "unet" / "config.json").read_text())
        scales = quantization_module.load_activation_scales(
            quantization_module.scale_key(unet_config))
    import torch
    from diffusers import LDMTextToImagePipeline
    from diffusers.models.attention_processor import AttnProcessor
    from transformers import AutoTokenizer

    dtype = torch.float16 if precision == "fp16" else torch.float32
    pipeline = LDMTextToImagePipeline.from_pretrained(directory, local_files_only=True,
                                                     torch_dtype=dtype)
    pipeline.bert.eval()
    pipeline.unet.eval()
    pipeline.vqvae.eval()
    pipeline.unet.set_attn_processor(AttnProcessor())
    pipeline.vqvae.set_attn_processor(AttnProcessor())
    validate_scheduler(pipeline.scheduler.config)
    if (pipeline.unet.config.sample_size != 32 or pipeline.unet.config.in_channels != 4
            or pipeline.bert.config.d_model != 1280 or pipeline.vae_scale_factor != 8):
        raise NotImplementedError("ldm_text2im component geometry does not match this checkpoint")
    unet_export = {}
    if scales is not None:
        quantization_module.quantize_unet(pipeline.unet, scales)
        unet_export = {"opset": quantization_module.ONNX_OPSET,
                       "configure": quantization_module.configure_build}
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True, use_fast=True)
    writer.set_header(family="ldm_text2im", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="ldm-text2im-") as temporary:
        root = Path(temporary)
        writer.add_bytes("text.plan", graph.export_plan(graph.TextGraph(pipeline.bert),
            (torch.zeros((1, 77), dtype=torch.int32),), ("input_ids",), "hidden_states", root / "text",
            verbose=bool(request.verbose)))
        writer.add_bytes("unet.plan", graph.export_plan(graph.DenoisingGraph(pipeline.unet, dtype),
            (torch.zeros((1, 4, 32, 32)), torch.zeros((1,)), torch.zeros((1, 77, 1280))),
            ("sample", "timestep", "encoder_hidden_states"), "noise", root / "unet",
            verbose=bool(request.verbose), **unet_export))
        writer.add_bytes("decoder.plan", graph.export_plan(graph.DecodeGraph(pipeline.vqvae, dtype),
            (torch.zeros((1, 4, 32, 32)),), ("latents",), "image", root / "decoder",
            verbose=bool(request.verbose)))
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json("runtime.json", {"context_length": 77, "context_width": 1280,
        "latent_size": 32, "latent_channels": 4, "image_size": 256,
        "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.sep_token_id,
        "scaling_factor": float(pipeline.vqvae.config.scaling_factor),
        "num_train_timesteps": int(pipeline.scheduler.config.num_train_timesteps),
        "steps_offset": int(pipeline.scheduler.config.steps_offset),
        "alphas_cumprod": pipeline.scheduler.alphas_cumprod.float().tolist()})
