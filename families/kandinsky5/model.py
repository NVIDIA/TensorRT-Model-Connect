# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned Kandinsky 5 generation profile."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("kandinsky5 supports text_to_image")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("kandinsky5 builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("kandinsky5 does not support max_prefill_tokens")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("kandinsky5 builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("kandinsky5 builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("kandinsky5 accepts image generation requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("kandinsky5 builds the 512-token text profile")
    if request.image_height not in (None, 1024) or request.image_width not in (None, 1024):
        raise NotImplementedError("kandinsky5 builds the 1024x1024 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "Kandinsky5T2IPipeline"
    ):
        raise ValueError("kandinsky5 requires Kandinsky5T2IPipeline")
    import torch
    from diffusers import Kandinsky5T2IPipeline, FlowMatchEulerDiscreteScheduler
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    from . import graph

    pipeline = Kandinsky5T2IPipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float32
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.text_encoder_2.eval()
    pipeline.text_encoder_2.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    for module in pipeline.vae.modules():
        if isinstance(module, Attention):
            module.set_processor(AttnProcessor2_0())
    cfg = pipeline.transformer.config
    if (
        cfg.in_visual_dim != 16
        or cfg.in_text_dim != 3584
        or cfg.in_text_dim2 != 768
        or cfg.num_visual_blocks != 50
        or cfg.visual_cond
        or cfg.attention_type != "regular"
        or pipeline.prompt_template_encode_start_idx != 41
    ):
        raise NotImplementedError("kandinsky5 requires the published T2I Lite transformer geometry")
    if (
        not isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler)
        or pipeline.scheduler.config.use_dynamic_shifting
        or pipeline.scheduler.config.stochastic_sampling
    ):
        raise NotImplementedError(
            "kandinsky5 requires the published deterministic static-shift flow Euler scheduler"
        )
    prefix, suffix = pipeline.prompt_template.split("{}")
    writer.set_header(family="kandinsky5", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="kandinsky5-") as temporary:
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
            "clip.plan",
            graph.export_plan(
                graph.ClipGraph(pipeline.text_encoder_2),
                (torch.ones((1, 77), dtype=torch.int32),),
                ("input_ids",),
                "pooled",
                root / "clip",
                mode="clip",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.DenoisingGraph(pipeline.transformer),
                (
                    torch.zeros((1, 16, 128, 128), dtype=torch.float32),
                    torch.zeros((1, 32, 3584), dtype=torch.float32),
                    torch.zeros((1, 768), dtype=torch.float32),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "pooled", "timestep"),
                "prediction",
                root / "denoiser",
                mode="denoiser",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.vae),
                (torch.zeros((1, 16, 128, 128), dtype=torch.float32),),
                ("latents",),
                "image",
                root / "decoder",
                mode="decoder",
                verbose=bool(request.verbose),
            ),
        )
    writer.add_bytes(
        "tokenizer.json", pipeline.tokenizer.tokenizer.backend_tokenizer.to_str().encode()
    )
    writer.add_bytes(
        "clip_tokenizer.json", pipeline.tokenizer_2.backend_tokenizer.to_str().encode()
    )
    writer.add_json(
        "runtime.json",
        {
            "height": 1024,
            "width": 1024,
            "latent_channels": 16,
            "latent_side": 128,
            "text_tokens": 512,
            "text_width": 3584,
            "requires_rotary_kernel": True,
            "pad_token_id": pipeline.tokenizer.tokenizer.pad_token_id,
            "clip_eos_token_id": pipeline.tokenizer_2.eos_token_id,
            "clip_pad_token_id": pipeline.tokenizer_2.pad_token_id,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "schedules": graph.compile_schedules(pipeline.scheduler),
        },
    )
