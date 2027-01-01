# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned DreamLite generation profile."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("dreamlite supports text_to_image")
    precision = (request.precision or "").lower()
    if request.backend != "trt" or precision not in ("fp16", "fp32"):
        raise NotImplementedError("dreamlite builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("dreamlite does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("dreamlite builds one image on one GPU")
    quantization = (request.quantization or "none").lower()
    if quantization not in ("none", "fp8") or request.fp32_layers:
        raise NotImplementedError("dreamlite supports quantization none or fp8")
    if quantization == "fp8" and precision != "fp16":
        raise NotImplementedError("dreamlite FP8 builds need precision fp16")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("dreamlite accepts image generation requests")
    if request.max_sequence_length not in (None, 200):
        raise NotImplementedError("dreamlite builds the 200-token text profile")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("dreamlite builds the 512x512 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "DreamLitePipeline"
    ):
        raise ValueError("dreamlite requires DreamLitePipeline")
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from . import graph

    # fp16 builds run the text backbone, the UNet and the decoder in fp16; every engine
    # input and output stays fp32, so the runtime is the same for both precisions.
    pipeline = graph.load_pipeline(
        directory, torch.float16 if precision == "fp16" else torch.float32
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.unet.eval()
    pipeline.vae.eval()
    if (
        pipeline.vae_scale_factor != 8
        or pipeline.vae.config.latent_channels != 4
        or pipeline.unet.config.encoder_hid_dim != 2048
        or pipeline.prompt_template_encode_generate_start_idx != 34
    ):
        raise NotImplementedError(
            "dreamlite requires the published text and image component geometry"
        )
    if (
        not isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler)
        or not pipeline.scheduler.config.use_dynamic_shifting
        or pipeline.scheduler.config.num_train_timesteps != 1000
    ):
        raise NotImplementedError("dreamlite requires dynamic-shift flow Euler sampling")
    if pipeline.prompt_template_encode_generate.count("{}") != 1:
        raise ValueError("dreamlite prompt template is malformed")
    prefix, suffix = pipeline.prompt_template_encode_generate.split("{}")
    rewrite = None
    if quantization == "fp8":
        from . import quantization as fp8

        names = fp8.projections(pipeline.unet)
        rewrite = fp8.Fp8Rewrite(pipeline.unet, fp8.calibrate(pipeline, names))
    writer.set_header(family="dreamlite", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="dreamlite-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                graph.TextGraph(pipeline.text_encoder.model.language_model),
                (torch.ones((1, 64), dtype=torch.int32),),
                ("input_ids",),
                "conditioning",
                root / "text",
                mode="text",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.DenoisingGraph(pipeline.unet),
                (
                    torch.zeros((1, 4, 64, 64)),
                    torch.zeros((1, 32, 2048)),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "timestep"),
                "prediction",
                root / "denoiser",
                mode="denoiser",
                verbose=bool(request.verbose),
                rewrite=rewrite,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.vae),
                (torch.zeros((1, 4, 64, 64)),),
                ("latents",),
                "image",
                root / "decoder",
                mode="decoder",
                verbose=bool(request.verbose),
            ),
        )
    writer.add_bytes("tokenizer.json", pipeline.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 512,
            "width": 512,
            "latent_channels": 4,
            "latent_side": 64,
            "text_tokens": 200,
            "text_width": 2048,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "schedules": graph.compile_schedules(pipeline.scheduler),
        },
    )
