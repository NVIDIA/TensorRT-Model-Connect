# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned EasyAnimate generation profile in BF16 (default) or FP32.

``quantization="fp8"`` or ``"nvfp4"`` quantizes the video denoiser (see quantization.py).
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile

PRECISIONS = ("bf16", "fp32")


def build(request, writer):
    if request.task != "text_to_video":
        raise ValueError("easyanimate supports text_to_video")
    precision = request.precision.lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("easyanimate builds backend=trt with precision=bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("easyanimate does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("easyanimate builds one video on one GPU")
    from .quantization import SUPPORTED

    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, *SUPPORTED) or request.fp32_layers:
        raise NotImplementedError(
            "easyanimate supports quantization fp8, nvfp4 or none, without fp32_layers"
        )
    if quantization and precision != "bf16":
        raise NotImplementedError("easyanimate quantizes BF16 builds")
    if request.video_num_frames not in (None, 9) or request.mtp_seq_len is not None:
        raise NotImplementedError("easyanimate accepts video generation requests")
    if request.max_sequence_length not in (None, 256):
        raise NotImplementedError("easyanimate builds the 256-token text profile")
    if request.image_height not in (None, 256) or request.image_width not in (None, 256):
        raise NotImplementedError("easyanimate builds the 256x256 nine-frame video profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "EasyAnimatePipeline"
    ):
        raise ValueError("easyanimate requires EasyAnimatePipeline")
    import torch
    from diffusers import EasyAnimatePipeline, FlowMatchEulerDiscreteScheduler
    from . import graph
    from .checkpoint import load_transformer

    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    pipeline = EasyAnimatePipeline.from_pretrained(
        directory,
        local_files_only=True,
        torch_dtype=dtype,
        transformer=load_transformer(directory / "transformer", dtype),
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    cfg = pipeline.transformer.config
    if (
        cfg.in_channels != 16
        or cfg.out_channels != 16
        or cfg.text_embed_dim != 3584
        or cfg.num_layers != 48
        or pipeline.vae_spatial_compression_ratio != 8
        or pipeline.vae_temporal_compression_ratio != 4
        or not pipeline.enable_text_attention_mask
    ):
        raise NotImplementedError(
            "easyanimate requires the published Qwen2-VL and V5.1 backbone geometry"
        )
    if (
        not isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler)
        or not pipeline.scheduler.config.use_dynamic_shifting
        or pipeline.scheduler.config.num_train_timesteps != 1000
        or pipeline.scheduler.config.get("invert_sigmas", False)
        or pipeline.scheduler.config.get("stochastic_sampling", False)
    ):
        raise NotImplementedError(
            "easyanimate requires deterministic dynamically shifted flow Euler sampling"
        )
    marker = "PROMPT_PLACEHOLDER"
    messages = [{"role": "user", "content": [{"type": "text", "text": marker}]}]
    template = pipeline.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if template.count(marker) != 1:
        raise ValueError("easyanimate prompt template is malformed")
    prefix, suffix = template.split(marker)
    if quantization:
        from .quantization import (
            apply,
            load_activation_scales,
            nvfp4_matmuls,
            rewrite_nvfp4,
            scale_key,
        )

        # The BF16 projection weights are quantized here; the calibrated activation
        # scales come from the family (see quantization.py).
        apply(
            pipeline.transformer, load_activation_scales(scale_key(cfg)), quantization=quantization
        )
        # The denoiser graph names its transformer "model".
        nvfp4 = nvfp4_matmuls(pipeline.transformer, "/model")
    writer.record_build(
        replace(request, precision=precision, image_height=256, image_width=256, video_num_frames=9)
    )
    writer.set_header(family="easyanimate", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="easyanimate-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                graph.TextGraph(pipeline.text_encoder.model.language_model),
                (torch.ones((1, 256), dtype=torch.int32), torch.ones((1, 256), dtype=torch.int32)),
                ("input_ids", "attention_mask"),
                "conditioning",
                root / "text",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.DenoisingGraph(pipeline.transformer),
                (
                    torch.zeros((1, 16, 3, 32, 32)),
                    torch.zeros((1, 256, 3584)),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "timestep"),
                "prediction",
                root / "denoiser",
                verbose=bool(request.verbose),
                quantized=bool(quantization),
                edit=(lambda network: rewrite_nvfp4(network, nvfp4)) if quantization else None,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.vae),
                (torch.zeros((1, 16, 3, 32, 32)),),
                ("latents",),
                "video",
                root / "decoder",
                verbose=bool(request.verbose),
            ),
        )
    writer.add_bytes("tokenizer.json", pipeline.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 256,
            "width": 256,
            "latent_channels": 16,
            "latent_side": 32,
            "text_tokens": 256,
            "text_width": 3584,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "schedules": graph.compile_schedules(pipeline.scheduler),
        },
    )
