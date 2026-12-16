# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build complete FP32 image editing from the pinned SDNQ checkpoint."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "images_text_to_image_edit":
        raise ValueError("chrono_sdnq supports images_text_to_image_edit")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("chrono_sdnq builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("chrono_sdnq does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("chrono_sdnq does not support max_prefill_tokens")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("chrono_sdnq builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("chrono_sdnq reconstructs the published weights into FP32")
    if request.video_num_frames not in (None, 5) or request.mtp_seq_len is not None:
        raise NotImplementedError(
            "chrono_sdnq builds five internal frames and returns the final image"
        )
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("chrono_sdnq builds the 512-token text profile")
    if request.image_height not in (None, 224) or request.image_width not in (None, 224):
        raise NotImplementedError("chrono_sdnq builds the 224x224 image profile")
    directory = Path(request.model_dir)
    if (
        json.loads((directory / "model_index.json").read_text()).get("_class_name")
        != "ChronoEditPipeline"
    ):
        raise ValueError("chrono_sdnq requires ChronoEditPipeline")
    import torch
    from diffusers import AutoencoderKLWan, ChronoEditTransformer3DModel, UniPCMultistepScheduler
    from transformers import (
        AutoTokenizer,
        CLIPVisionConfig,
        CLIPVisionModelWithProjection,
        UMT5Config,
        UMT5EncoderModel,
    )
    from . import graph
    from .weights import load_component

    torch.set_float32_matmul_precision("highest")
    scheduler = UniPCMultistepScheduler.from_pretrained(
        directory / "scheduler", local_files_only=True
    )
    cfg = scheduler.config
    if (
        cfg.solver_order != 2
        or cfg.solver_type != "bh2"
        or cfg.prediction_type != "flow_prediction"
        or not cfg.use_flow_sigmas
        or cfg.flow_shift != 5
        or not cfg.predict_x0
        or cfg.thresholding
        or cfg.disable_corrector
        or not cfg.lower_order_final
        or cfg.final_sigmas_type != "zero"
        or cfg.use_dynamic_shifting
    ):
        raise NotImplementedError("chrono_sdnq requires the published order-2 BH2 flow scheduler")
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)

    def text_graph():
        model = load_component(
            directory / "text_encoder", UMT5EncoderModel, UMT5Config, shared_embedding=True
        )
        model.set_attn_implementation("eager")
        if model.config.d_model != 4096:
            raise NotImplementedError("chrono_sdnq requires its published UMT5 encoder")
        return graph.TextGraph(model)

    def image_graph():
        model = load_component(
            directory / "image_encoder", CLIPVisionModelWithProjection, CLIPVisionConfig
        )
        model.set_attn_implementation("eager")
        if (
            model.config.hidden_size != 1280
            or model.config.image_size != 224
            or model.config.patch_size != 14
        ):
            raise NotImplementedError("chrono_sdnq requires its published CLIP vision encoder")
        return graph.ImageGraph(model)

    def vae_graph(encode):
        model = load_component(directory / "vae", AutoencoderKLWan)
        if model.config.z_dim != 16 or tuple(model.config.temperal_downsample) != (
            False,
            True,
            True,
        ):
            raise NotImplementedError("chrono_sdnq requires its published causal VAE")
        return graph.EncodeGraph(model) if encode else graph.DecodeGraph(model)

    def denoising_graph():
        model = load_component(directory / "transformer", ChronoEditTransformer3DModel)
        cfg = model.config
        if (
            cfg.in_channels != 36
            or cfg.out_channels != 16
            or cfg.num_layers != 40
            or cfg.num_attention_heads != 40
            or tuple(cfg.patch_size) != (1, 2, 2)
            or cfg.rope_temporal_skip_len != 8
        ):
            raise NotImplementedError("chrono_sdnq requires its complete published transformer")
        model.condition_embedder.time_embedder.cuda()
        return graph.DenoisingGraph(model)

    writer.set_header(family="chrono_sdnq", task=request.task, backend=request.backend)
    components = [
        (
            "text",
            text_graph,
            (torch.ones(1, 512, dtype=torch.int32), torch.ones(1, 512, dtype=torch.int32)),
            ("input_ids", "attention_mask"),
            "conditioning",
        ),
        ("image", image_graph, (torch.zeros(1, 3, 224, 224),), ("pixels",), "image_features"),
        (
            "encoder",
            lambda: vae_graph(True),
            (torch.zeros(1, 3, 224, 224),),
            ("image",),
            "image_condition",
        ),
        (
            "denoiser",
            denoising_graph,
            (
                torch.zeros(1, 16, 2, 28, 28),
                torch.zeros(1, 20, 2, 28, 28),
                torch.zeros(1, 512, 4096),
                torch.zeros(1, 257, 1280),
                torch.ones(1),
            ),
            ("sample", "image_condition", "conditioning", "image_features", "timestep"),
            "prediction",
        ),
        (
            "decoder",
            lambda: vae_graph(False),
            (torch.zeros(1, 16, 2, 28, 28),),
            ("latents",),
            "image",
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="chrono-sdnq-") as temporary:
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
                ),
            )
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count)
        schedules.append(
            {
                "time": scheduler.timesteps.float().tolist(),
                "sigma": scheduler.sigmas.float().tolist(),
            }
        )
    processor = json.loads((directory / "image_processor/preprocessor_config.json").read_text())
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 224,
            "width": 224,
            "frames": 5,
            "text_tokens": 512,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "image_mean": processor["image_mean"],
            "image_std": processor["image_std"],
            "schedules": schedules,
        },
    )
