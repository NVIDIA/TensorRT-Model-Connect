# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned CogView3-Plus generation profile."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("cogview3_plus supports text_to_image")
    precision = (request.precision or "").lower()
    if request.backend != "trt" or precision not in ("bf16", "fp32"):
        raise NotImplementedError("cogview3_plus builds backend=trt with precision bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cogview3_plus does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("cogview3_plus builds one image on one GPU")
    quantization = (request.quantization or "none").lower()
    if quantization not in ("none", "fp8") or request.fp32_layers:
        raise NotImplementedError("cogview3_plus supports quantization none or fp8")
    if quantization == "fp8" and precision != "bf16":
        raise NotImplementedError("cogview3_plus FP8 builds need precision bf16")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("cogview3_plus accepts image generation requests")
    if request.max_sequence_length not in (None, 224):
        raise NotImplementedError("cogview3_plus builds the 224-token text profile")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("cogview3_plus builds the 512x512 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "CogView3PlusPipeline"
    ):
        raise ValueError("cogview3_plus requires CogView3PlusPipeline")
    import torch
    from diffusers import CogView3PlusPipeline, CogVideoXDDIMScheduler
    from . import graph

    # bf16 builds run the T5 encoder, the transformer and the VAE in bf16; every
    # engine input and output stays fp32, so the runtime is unchanged.
    pipeline = CogView3PlusPipeline.from_pretrained(
        directory,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if precision == "bf16" else torch.float32,
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    if (
        pipeline.vae_scale_factor != 8
        or pipeline.transformer.config.in_channels != 16
        or pipeline.text_encoder.config.d_model != 4096
        or pipeline.vae.config.latent_channels != 16
    ):
        raise NotImplementedError("cogview3_plus requires the published component geometry")
    scheduler = pipeline.scheduler
    if (
        not isinstance(scheduler, CogVideoXDDIMScheduler)
        or scheduler.config.prediction_type != "v_prediction"
        or scheduler.config.clip_sample
        or scheduler.config.num_train_timesteps != 1000
        or scheduler.init_noise_sigma != 1
    ):
        raise NotImplementedError(
            "cogview3_plus requires the published deterministic velocity DDIM scheduler"
        )
    rewrite = None
    if quantization == "fp8":
        from .quantization import Fp8Rewrite

        rewrite = Fp8Rewrite(pipeline.transformer)
    schedules = graph.compile_schedules(scheduler)
    writer.set_header(family="cogview3_plus", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="cogview3-plus-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                graph.TextGraph(pipeline.text_encoder),
                (torch.ones((1, 224), dtype=torch.int32),),
                ("input_ids",),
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
                    torch.zeros((1, 16, 64, 64), dtype=torch.float32),
                    torch.zeros((1, 224, 4096), dtype=torch.float32),
                    torch.ones((1,), dtype=torch.int32),
                ),
                ("sample", "conditioning", "timestep"),
                "prediction",
                root / "denoiser",
                verbose=bool(request.verbose),
                rewrite=rewrite,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.vae),
                (torch.zeros((1, 16, 64, 64), dtype=torch.float32),),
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
            "text_tokens": 224,
            "text_width": 4096,
            "eos_token_id": pipeline.tokenizer.eos_token_id,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "schedules": schedules,
        },
    )
