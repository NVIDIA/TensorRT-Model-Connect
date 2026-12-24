# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build all UNet weights and the published single-step consistency sampler."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "class_id_to_image":
        raise ValueError("consistency_model supports class_id_to_image")
    if request.backend != "trt" or request.precision not in ("fp16", "fp32"):
        raise NotImplementedError("consistency_model builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("consistency_model does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("consistency_model builds one image on one GPU")
    quantization_mode = request.quantization or "none"
    if quantization_mode not in ("none", "fp8") or request.fp32_layers:
        raise NotImplementedError("consistency_model builds fp16 or FP32, optionally FP8 quantized")
    if quantization_mode == "fp8" and request.precision != "fp16":
        raise NotImplementedError("consistency_model FP8 quantization builds with precision fp16")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError(
            "consistency_model accepts class-conditioned image generation requests"
        )
    if request.max_sequence_length is not None:
        raise NotImplementedError("consistency_model does not use a text sequence profile")
    if request.image_height not in (None, 64) or request.image_width not in (None, 64):
        raise NotImplementedError("consistency_model builds 64x64 images")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "ConsistencyModelPipeline"
    ):
        raise ValueError("consistency_model requires ConsistencyModelPipeline")
    import torch
    from diffusers import ConsistencyModelPipeline
    from diffusers.models.attention_processor import Attention, AttnProcessor
    from . import graph, quantization

    pipeline = ConsistencyModelPipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float32
    )
    model = pipeline.unet.eval()
    config = model.config
    if (
        config.sample_size != 64
        or config.in_channels != 3
        or config.out_channels != 3
        or config.num_class_embeds != 1000
        or config.class_embed_type is not None
        or config.time_embedding_type != "positional"
    ):
        raise NotImplementedError(
            "consistency_model requires the published class-conditioned ImageNet64 geometry"
        )
    if (
        pipeline.scheduler.__class__.__name__ != "CMStochasticIterativeScheduler"
        or not pipeline.scheduler.config.clip_denoised
    ):
        raise NotImplementedError(
            "consistency_model requires the published clipped consistency scheduler"
        )
    for module in model.modules():
        if isinstance(module, Attention):
            module.set_processor(AttnProcessor())
    # FP32 weights of the quantized convolutions, taken before the fp16 conversion.
    quant = quantization.quant_context(model) if quantization_mode == "fp8" else None
    writer.set_header(family="consistency_model", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="consistency-model-") as temporary:
        writer.add_bytes(
            "model.plan",
            graph.export_plan(
                graph.GenerationGraph(
                    model,
                    pipeline.scheduler,
                    torch.float16 if request.precision == "fp16" else torch.float32,
                ),
                Path(temporary),
                verbose=bool(request.verbose),
                quant=quant,
            ),
        )
    writer.add_json(
        "runtime.json", {"height": 64, "width": 64, "classes": 1000, "latent_elements": 3 * 64 * 64}
    )
