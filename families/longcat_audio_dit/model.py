# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build UMT5 conditioning, flow generation and waveform decoding.

fp16 (the default) runs the flow transformer and the waveform decoder in float16;
fp32 runs every engine in float32. UMT5 conditioning stays float32 in both, and
every engine input and output is float32, so the native runtime is the same.
"""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_audio":
        raise ValueError("longcat_audio_dit supports text_to_audio")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in ("fp16", "fp32"):
        raise NotImplementedError("longcat_audio_dit builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("longcat_audio_dit does not support dynamic_kv_cache")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("longcat_audio_dit builds one audio clip on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("longcat_audio_dit builds unquantized fp16 or FP32")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("longcat_audio_dit accepts audio generation requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("longcat_audio_dit builds the 512-token text profile")
    directory = Path(request.model_dir)
    if json.loads((directory / "model_index.json").read_text()).get("_class_name") != "LongCatAudioDiTPipeline":
        raise ValueError("longcat_audio_dit requires LongCatAudioDiTPipeline")
    import torch
    from diffusers import LongCatAudioDiTPipeline, FlowMatchEulerDiscreteScheduler
    from . import graph
    dtype = graph.PRECISIONS[precision]
    # The published checkpoint omits scheduler assets. This is the pipeline
    # constructor's own documented default, with no learned scheduler weights.
    scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0, invert_sigmas=True)
    pipeline = LongCatAudioDiTPipeline.from_pretrained(directory, local_files_only=True,
        torch_dtype=torch.float32, scheduler=scheduler)
    pipeline.text_encoder.eval()
    pipeline.text_encoder.set_attn_implementation("eager")
    pipeline.transformer.eval()
    pipeline.vae.eval()
    if (pipeline.sample_rate != 24000 or pipeline.vae_scale_factor != 2048
            or pipeline.latent_dim != 64 or pipeline.text_encoder.config.d_model != 768
            or pipeline.transformer.config.dit_dim != 1536 or not pipeline.transformer.config.cross_attn):
        raise NotImplementedError("longcat_audio_dit requires the published component geometry")
    frames = 24000 // 2048
    writer.set_header(family="longcat_audio_dit", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="longcat-audio-dit-") as temporary:
        root = Path(temporary)
        writer.add_bytes("text.plan", graph.export_plan(graph.TextGraph(pipeline.text_encoder),
            (torch.ones((1, 32), dtype=torch.int32),), ("input_ids",), "conditioning", root / "text",
            dynamic_text="input_ids", verbose=bool(request.verbose)))
        writer.add_bytes("denoiser.plan", graph.export_plan(graph.DenoisingGraph(pipeline.transformer, dtype),
            (torch.zeros((1, frames, 64)), torch.zeros((1,)), torch.zeros((1, 32, 768))),
            ("sample", "timestep", "conditioning"), "flow", root / "denoiser",
            dynamic_text="conditioning", verbose=bool(request.verbose)))
        writer.add_bytes("decoder.plan", graph.export_plan(graph.DecodeGraph(pipeline.vae, dtype),
            (torch.zeros((1, frames, 64)),), ("latents",), "waveform", root / "decoder",
            verbose=bool(request.verbose)))
    # Compile the scheduler's time grid and Euler coefficients for each supported
    # step count. They are model runtime data, like rotary or diffusion tables.
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(sigmas=torch.linspace(1.0, 1.0 / count, count, dtype=torch.float32).tolist())
        schedules.append({"time": (scheduler.timesteps / scheduler.config.num_train_timesteps).tolist(),
            "delta": (scheduler.sigmas[1:] - scheduler.sigmas[:-1]).tolist()})
    writer.add_bytes("tokenizer.json", pipeline.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json("runtime.json", {"latent_frames": frames, "latent_dim": 64,
        "sample_rate": 24000, "output_samples": frames * 2048, "max_text_length": 512,
        "eos_token_id": pipeline.tokenizer.eos_token_id, "schedules": schedules})
