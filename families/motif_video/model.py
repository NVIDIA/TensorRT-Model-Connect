# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete pinned Motif-Video generation profile."""

import json
from pathlib import Path
import tempfile

# The first entry is the default precision; FP32 builds the original all-FP32 engines.
PRECISIONS = ("bf16", "fp32")


def build(request, writer):
    if request.task != "text_to_video":
        raise ValueError("motif_video supports text_to_video")
    if request.backend != "trt" or request.precision not in PRECISIONS:
        raise NotImplementedError(
            "motif_video builds backend=trt with precision " + " or ".join(PRECISIONS)
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("motif_video does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("motif_video builds one video on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("motif_video builds unquantized engines")
    if request.video_num_frames not in (None, 9) or request.mtp_seq_len is not None:
        raise NotImplementedError("motif_video accepts video generation requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("motif_video builds the 512-token text profile")
    if request.image_height not in (None, 256) or request.image_width not in (None, 256):
        raise NotImplementedError("motif_video builds the 256x256 nine-frame video profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "MotifVideoPipeline"
    ):
        raise ValueError("motif_video requires MotifVideoPipeline")
    import torch
    from diffusers import MotifVideoPipeline, FlowMatchEulerDiscreteScheduler
    from . import graph

    pipeline = MotifVideoPipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float32
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    cfg = pipeline.transformer.config
    if (
        cfg.in_channels != 33
        or cfg.out_channels != 16
        or cfg.text_embed_dim != 2560
        or pipeline.vae_scale_factor_spatial != 8
        or pipeline.vae_scale_factor_temporal != 4
        or pipeline.text_encoder.config.text_config.sliding_window != 1024
    ):
        raise NotImplementedError(
            "motif_video requires the published backbone and 512-token encoder geometry"
        )
    scheduler = pipeline.scheduler
    if (
        not isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        or scheduler.config.shift != 1
        or scheduler.config.use_dynamic_shifting
        or scheduler.config.get("invert_sigmas", False)
    ):
        raise NotImplementedError(
            "motif_video requires the model-index-selected unit-shift Euler scheduler"
        )
    guider = pipeline.guider.config
    expected = {
        "guidance_scale": 8.0,
        "adaptive_projected_guidance_momentum": 0.1,
        "adaptive_projected_guidance_rescale": 12.0,
        "adaptive_projected_guidance_norm_dim": [-1, -2, -4],
        "eta": 1.0,
        "guidance_rescale": 0.0,
        "use_original_formulation": True,
        "start": 0.0,
        "stop": 1.0,
        "enabled": True,
    }
    if any(guider[key] != value for key, value in expected.items()):
        raise NotImplementedError("motif_video requires the published APG recipe")
    text = graph.TextGraph(pipeline.text_encoder.text_model)
    denoiser = graph.DenoisingGraph(pipeline.transformer)
    decoder = graph.DecodeGraph(pipeline.vae)
    if request.precision == "bf16":
        # BF16 weights, matrix products, convolutions, attention and hidden states; the
        # timestep, the RMS normalization statistics and the engine inputs and outputs stay
        # FP32, so the runtime contract does not change.
        text = graph.Precision(text, torch.bfloat16)
        denoiser = graph.Precision(denoiser, torch.bfloat16, exact=(3,))
        decoder = graph.Precision(decoder, torch.bfloat16)
    writer.set_header(family="motif_video", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="motif-video-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                text,
                (torch.ones((1, 512), dtype=torch.int32), torch.ones((1, 512), dtype=torch.int32)),
                ("input_ids", "attention_mask"),
                "conditioning",
                root / "text",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                denoiser,
                (
                    torch.zeros((1, 16, 3, 32, 32), dtype=torch.float32),
                    torch.zeros((1, 512, 2560), dtype=torch.float32),
                    torch.ones((1, 512), dtype=torch.int32),
                    torch.ones((1,), dtype=torch.float32),
                ),
                ("sample", "conditioning", "attention_mask", "timestep"),
                "prediction",
                root / "denoiser",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                decoder,
                (torch.zeros((1, 16, 3, 32, 32), dtype=torch.float32),),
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
            "text_tokens": 512,
            "text_width": 2560,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "prompt_prefix": "",
            "prompt_suffix": "",
            "schedules": graph.compile_schedules(scheduler),
        },
    )
