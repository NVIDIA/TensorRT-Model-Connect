# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned Nucleus-Image generation profile."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("nucleus_image supports text_to_image")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("nucleus_image builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nucleus_image does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("nucleus_image builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("nucleus_image builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("nucleus_image accepts image generation requests")
    if request.max_sequence_length not in (None, 256):
        raise NotImplementedError("nucleus_image builds the 256-token text profile")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("nucleus_image builds the 512x512 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "NucleusMoEImagePipeline"
    ):
        raise ValueError("nucleus_image requires NucleusMoEImagePipeline")
    import torch
    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        NucleusMoEImagePipeline,
        NucleusMoEImageTransformer2DModel,
    )
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from . import graph

    processor = Qwen3VLProcessor.from_pretrained(directory / "processor", local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        directory / "scheduler", local_files_only=True
    )
    # Formatting and schedules need no neural weights. Load each complete
    # component only for its own export so the other checkpoints do not overlap
    # with TensorRT's parser, optimizer and serialized-plan allocations.
    pipeline = NucleusMoEImagePipeline(
        transformer=None, scheduler=scheduler, vae=None, text_encoder=None, processor=processor
    )
    if pipeline.default_return_index != -8 or processor.tokenizer.padding_side != "right":
        raise NotImplementedError("nucleus_image requires the published text-conditioning profile")
    if (
        not isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        or scheduler.config.use_dynamic_shifting
        or scheduler.config.shift != 1
        or scheduler.config.get("stochastic_sampling", False)
        or scheduler.config.get("invert_sigmas", False)
    ):
        raise NotImplementedError("nucleus_image requires the published unit-shift Euler scheduler")
    marker = "PROMPT_PLACEHOLDER"
    template = pipeline._format_prompt(marker)
    if template.count(marker) != 1:
        raise ValueError("nucleus_image cannot derive the prompt template")
    prefix, suffix = template.split(marker)

    def text_graph():
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            directory / "text_encoder", local_files_only=True, torch_dtype=torch.float32
        )
        if encoder.config.text_config.hidden_size != 4096:
            raise NotImplementedError("nucleus_image requires the published text backbone")
        encoder.eval()
        encoder.set_attn_implementation("eager")
        return graph.TextGraph(encoder.model.language_model)

    def denoising_graph():
        transformer = NucleusMoEImageTransformer2DModel.from_pretrained(
            directory / "transformer", local_files_only=True, torch_dtype=torch.float32
        )
        if transformer.config.in_channels != 64 or transformer.config.num_experts != 64:
            raise NotImplementedError("nucleus_image requires the published expert-choice backbone")
        # Materialize the source timestep frequencies on the build device
        # before export moves the complete component to CPU.
        transformer.time_text_embed.cuda()
        return graph.DenoisingGraph(transformer.eval())

    def decode_graph():
        vae = AutoencoderKLQwenImage.from_pretrained(
            directory / "vae", local_files_only=True, torch_dtype=torch.float32
        )
        if 2 ** len(vae.temperal_downsample) != 8 or vae.config.z_dim != 16:
            raise NotImplementedError("nucleus_image requires the published VAE geometry")
        return graph.DecodeGraph(vae.eval())

    writer.set_header(family="nucleus_image", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="nucleus-image-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                text_graph(),
                (torch.ones((1, 256), dtype=torch.int32), torch.ones((1, 256), dtype=torch.int32)),
                ("input_ids", "attention_mask"),
                "conditioning",
                root / "text",
                verbose=bool(request.verbose),
                text_inputs=("input_ids", "attention_mask"),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                denoising_graph(),
                (
                    torch.zeros((1, 16, 64, 64)),
                    torch.zeros((1, 256, 4096)),
                    torch.ones((1, 256), dtype=torch.int32),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "attention_mask", "timestep"),
                "prediction",
                root / "denoiser",
                verbose=bool(request.verbose),
                text_inputs=("conditioning", "attention_mask"),
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                decode_graph(),
                (torch.zeros((1, 16, 64, 64)),),
                ("latents",),
                "image",
                root / "decoder",
                verbose=bool(request.verbose),
            ),
        )
    writer.add_bytes(
        "tokenizer.json", pipeline.processor.tokenizer.backend_tokenizer.to_str().encode()
    )
    writer.add_json(
        "runtime.json",
        {
            "height": 512,
            "width": 512,
            "latent_channels": 16,
            "latent_side": 64,
            "text_tokens": 256,
            "text_width": 4096,
            "pad_token_id": pipeline.processor.tokenizer.pad_token_id,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "schedules": graph.compile_schedules(scheduler),
        },
    )
