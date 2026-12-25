# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Gemma conditioning, Sana flow prediction and DC autoencoder decoding in BF16 or FP32."""

import inspect
import json
from pathlib import Path
import tempfile


PRECISIONS = {"bf16": "bfloat16", "fp32": "float32"}


def validate_scheduler(config):
    expected = {
        "algorithm_type": "dpmsolver++",
        "prediction_type": "flow_prediction",
        "solver_order": 2,
        "solver_type": "midpoint",
        "use_flow_sigmas": True,
        "final_sigmas_type": "zero",
        "lower_order_final": True,
        "thresholding": False,
        "num_train_timesteps": 1000,
        "flow_shift": 3.0,
        "use_karras_sigmas": False,
        "use_lu_lambdas": False,
        "use_exponential_sigmas": False,
        "use_beta_sigmas": False,
    }
    if any(config[key] != value for key, value in expected.items()):
        raise NotImplementedError(
            "sana requires its published deterministic DPM-Solver++ flow schedule"
        )


def build(request, writer):
    if request.task != "text_to_image":
        raise ValueError("sana supports text_to_image")
    precision = (request.precision or "bf16").lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("sana builds backend=trt with precision=bf16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("sana does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("sana builds one image on one GPU")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8") or request.fp32_layers:
        raise NotImplementedError("sana builds unquantized BF16 or FP32, or FP8 from BF16")
    if quantization is not None and precision != "bf16":
        raise NotImplementedError("sana fp8 quantization requires precision=bf16")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("sana accepts text-to-image requests")
    if request.max_sequence_length not in (None, 300):
        raise NotImplementedError("sana builds the published 300-token conditioning profile")
    if request.image_height not in (None, 1024) or request.image_width not in (None, 1024):
        raise NotImplementedError("sana builds the checkpoint's 1024x1024 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "SanaPipeline"
    ):
        raise ValueError("sana requires SanaPipeline")
    import torch
    from diffusers import SanaPipeline
    from . import graph

    pipeline = SanaPipeline.from_pretrained(
        directory,
        local_files_only=True,
        variant="bf16",
        torch_dtype=getattr(torch, PRECISIONS[precision]),
    )
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    validate_scheduler(pipeline.scheduler.config)
    if (
        pipeline.vae_scale_factor != 32
        or pipeline.text_encoder.config.hidden_size != 2304
        or pipeline.text_encoder.config.vocab_size != 256000
        or pipeline.transformer.config.sample_size != 32
        or pipeline.transformer.config.in_channels != 32
        or pipeline.transformer.config.out_channels != 32
    ):
        raise NotImplementedError("sana checkpoint geometry does not match this profile")
    if quantization is not None:
        from .quantization import quantize_denoiser

        quantize_denoiser(pipeline.transformer, quantization)
    instruction = "\n".join(
        inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    )
    context = 300
    encoder_length = len(pipeline.tokenizer.encode(instruction)) + context - 2
    writer.set_header(family="sana", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="sana-") as temporary:
        root = Path(temporary)
        ids = torch.full((1, encoder_length), pipeline.tokenizer.bos_token_id, dtype=torch.int32)
        mask = torch.ones_like(ids)
        mask[:, -10:] = 0
        writer.add_bytes(
            "text.plan",
            graph.export_plan(
                graph.TextGraph(pipeline.text_encoder),
                (ids, mask),
                ("input_ids", "attention_mask"),
                "hidden_states",
                root / "text",
                text_lengths=(context, encoder_length),
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "denoiser.plan",
            graph.export_plan(
                graph.DenoisingGraph(pipeline.transformer),
                (
                    torch.zeros((1, 32, 32, 32)),
                    torch.zeros((1,)),
                    torch.zeros((1, context, 2304)),
                    torch.ones((1, context), dtype=torch.int32),
                ),
                ("sample", "timestep", "encoder_hidden_states", "encoder_attention_mask"),
                "flow",
                root / "denoiser",
                verbose=bool(request.verbose),
                detailed=quantization is not None,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecodeGraph(pipeline.vae),
                (torch.zeros((1, 32, 32, 32)),),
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
            "context_length": context,
            "encoder_length": encoder_length,
            "instruction": instruction,
            "pad_token_id": pipeline.tokenizer.pad_token_id,
            "bos_token_id": pipeline.tokenizer.bos_token_id,
            "scaling_factor": float(pipeline.vae.config.scaling_factor),
            "timestep_scale": float(pipeline.transformer.config.timestep_scale),
        },
    )
