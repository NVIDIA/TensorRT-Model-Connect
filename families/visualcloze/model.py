# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete fixed two-row VisualCloze generation profile in bf16 or FP32."""

import json
from pathlib import Path
import tempfile

from .support import PRECISIONS


def build(request, writer):
    if request.task != "images_text_to_image_edit":
        raise ValueError("visualcloze supports images_text_to_image_edit")
    if request.backend != "trt" or request.precision not in PRECISIONS:
        raise NotImplementedError("visualcloze builds backend=trt with precision bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("visualcloze does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("visualcloze builds one query on one GPU")
    if request.quantization not in (None, "none", "fp8") or request.fp32_layers:
        raise NotImplementedError("visualcloze supports quantization none or fp8")
    quantized = request.quantization == "fp8"
    if quantized and request.precision != "bf16":
        raise NotImplementedError("visualcloze fp8 builds with precision bf16")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("visualcloze accepts image editing requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("visualcloze builds the 512-token text profile")
    if request.image_height not in (None, 384) or request.image_width not in (None, 384):
        raise NotImplementedError("visualcloze builds 384x384 cells")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "VisualClozePipeline"
    ):
        raise ValueError("visualcloze requires VisualClozePipeline")
    import torch
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
    from transformers import AutoTokenizer, CLIPTextModel, T5EncoderModel
    from . import graph, quantization

    # Every engine keeps FP32 inputs and outputs, so the native runtime is the same for
    # both precisions; bf16 runs the components themselves in bf16.
    dtype = torch.bfloat16 if request.precision == "bf16" else torch.float32

    def edge(module):
        return graph.Precision(module, dtype) if dtype != torch.float32 else module

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        directory / "scheduler", local_files_only=True
    )
    if not scheduler.config.use_dynamic_shifting or scheduler.config.invert_sigmas:
        raise NotImplementedError("visualcloze requires its published dynamic flow scheduler")
    clip_tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)
    t5_tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer_2", local_files_only=True)

    def clip_graph():
        model = CLIPTextModel.from_pretrained(
            directory / "text_encoder", local_files_only=True, torch_dtype=dtype
        ).eval()
        model.set_attn_implementation("eager")
        if model.config.hidden_size != 768:
            raise NotImplementedError("visualcloze requires its published CLIP backbone")
        return edge(graph.TextGraph(model, pooled=True))

    def text_graph():
        model = T5EncoderModel.from_pretrained(
            directory / "text_encoder_2", local_files_only=True, torch_dtype=dtype
        ).eval()
        model.set_attn_implementation("eager")
        if model.config.d_model != 4096:
            raise NotImplementedError("visualcloze requires its published T5 backbone")
        return edge(graph.TextGraph(model))

    def vae_graph(encode):
        model = AutoencoderKL.from_pretrained(
            directory / "vae", local_files_only=True, torch_dtype=dtype
        ).eval()
        if model.config.latent_channels != 16 or len(model.config.block_out_channels) != 4:
            raise NotImplementedError("visualcloze requires its published VAE geometry")
        return edge(graph.EncodeGraph(model) if encode else graph.DecodeGraph(model))

    def denoising_graph():
        # FP8: the activation maxima are calibrated on the GPU before the export copy loads.
        maxima = quantization.calibrate(directory) if quantized else None
        model = FluxTransformer2DModel.from_pretrained(
            directory / "transformer", local_files_only=True, torch_dtype=dtype
        ).eval()
        cfg = model.config
        if (
            cfg.in_channels != 384
            or cfg.out_channels != 64
            or not cfg.guidance_embeds
            or cfg.num_layers != 19
            or cfg.num_single_layers != 38
        ):
            raise NotImplementedError(
                "visualcloze requires its complete published fill transformer"
            )
        if quantized:
            quantization.split_projections(model)
            quantization.apply(model, maxima)
        model.time_text_embed.cuda()
        return edge(graph.DenoisingGraph(model))

    writer.set_header(family="visualcloze", task=request.task, backend=request.backend)
    components = [
        ("clip", clip_graph, (torch.ones(1, 77, dtype=torch.int32),), ("input_ids",), "pooled"),
        (
            "text",
            text_graph,
            (torch.ones(1, 512, dtype=torch.int32),),
            ("input_ids",),
            "conditioning",
        ),
        (
            "encoder",
            lambda: vae_graph(True),
            (torch.zeros(1, 3, 384, 768),),
            ("image",),
            "posterior",
        ),
        (
            "denoiser",
            denoising_graph,
            (
                torch.zeros(1, 2304, 384),
                torch.zeros(1, 512, 4096),
                torch.zeros(1, 768),
                torch.ones(1),
                torch.ones(1),
            ),
            ("sample", "conditioning", "pooled", "timestep", "guidance"),
            "prediction",
        ),
        ("decoder", lambda: vae_graph(False), (torch.zeros(1, 16, 48, 96),), ("latents",), "image"),
    ]
    translations = quantization.onnx_translations() if quantized else None
    with tempfile.TemporaryDirectory(prefix="visualcloze-") as temporary:
        for name, factory, inputs, names, output in components:
            writer.add_bytes(
                name + ".plan",
                graph.export_plan(
                    factory(),
                    inputs,
                    names,
                    output,
                    Path(temporary) / name,
                    verbose=bool(request.verbose),
                    translations=translations if name == "denoiser" else None,
                ),
            )
    writer.add_bytes("clip_tokenizer.json", clip_tokenizer.backend_tokenizer.to_str().encode())
    writer.add_bytes("tokenizer.json", t5_tokenizer.backend_tokenizer.to_str().encode())
    vae_config = json.loads((directory / "vae/config.json").read_text())
    writer.add_json(
        "runtime.json",
        {
            "height": 384,
            "width": 384,
            "text_tokens": 512,
            "clip_eos_token_id": clip_tokenizer.eos_token_id,
            "clip_pad_token_id": clip_tokenizer.pad_token_id,
            "eos_token_id": t5_tokenizer.eos_token_id,
            "pad_token_id": t5_tokenizer.pad_token_id,
            "vae_scale": vae_config["scaling_factor"],
            "vae_shift": vae_config["shift_factor"],
            "schedules": graph.compile_schedules(scheduler),
        },
    )
