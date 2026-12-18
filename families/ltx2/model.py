# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a family-owned joint LTX-2 bundle for the native Task runtime."""

import gc
import json
from pathlib import Path
import tempfile


def _write_engine(
    writer,
    name,
    module,
    inputs,
    input_names,
    output_names,
    verbose,
    *,
    round_bf16_elementwise=False,
):
    import torch
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    print(f"[ltx2] Exporting {name}", flush=True)
    # External tensor data is required: the joint model exceeds ONNX's 2 GB
    # protobuf limit. Neither the ONNX weights nor the plan are copied into a
    # Python bytes object, which would duplicate tens of GB of host storage.
    with tempfile.TemporaryDirectory(prefix="trtmc-ltx2-export-") as directory:
        path = Path(directory) / "model.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                inputs,
                str(path),
                input_names=input_names,
                output_names=output_names,
                opset_version=17,
                dynamo=False,
                external_data=True,
                do_constant_folding=True,
            )
        if round_bf16_elementwise:
            from .export import preserve_bf16_elementwise_rounding

            preserve_bf16_elementwise_rounding(path)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        print(f"[ltx2] Importing and building {name}", flush=True)
        if not parser.parse_from_file(str(path)):
            raise RuntimeError(
                "LTX-2 ONNX import failed for "
                + name
                + ": "
                + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            )
        config = builder.create_builder_config()
        config.builder_optimization_level = 0
        config.clear_flag(trt.BuilderFlag.TF32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("LTX-2 TensorRT build failed for " + name)
        with writer.open_section(name) as stream:
            stream.write(memoryview(plan))
        print(f"[ltx2] Built {name}: {memoryview(plan).nbytes} bytes", flush=True)
    del plan, parser, network, config, builder
    gc.collect()


def _config(root, component):
    return json.loads((root / component / "config.json").read_text())


def build(request, writer):
    """Build a complete synchronized AV path with no Python inference runtime."""
    if request.task != "text_to_audio_video":
        raise ValueError("LTX-2 supports task=text_to_audio_video")
    if request.backend != "trt":
        raise ValueError("LTX-2 currently supports only the trt backend")
    if request.precision != "bf16":
        raise ValueError("LTX-2 supports BF16 components with explicit FP32 codecs")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("LTX-2 currently supports one GPU")
    if request.max_batch_size != 1:
        raise ValueError("LTX-2 currently supports batch one")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("LTX-2 does not support quantization or per-layer precision overrides")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ltx2 does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise ValueError("LTX-2 does not support speculative decoding")
    root = Path(request.model_dir)
    height, width = request.image_height or 128, request.image_width or 128
    frames = request.video_num_frames or 9
    length = request.max_sequence_length or 128
    if min(height, width) < 64 or height % 32 or width % 32:
        raise ValueError("LTX-2 dimensions must be multiples of 32 and at least 64")
    if frames < 9 or (frames - 1) % 8:
        raise ValueError("LTX-2 frames must equal 8*n+1, n>=1")
    if length < 128 or length > 1024 or length % 128:
        raise ValueError("LTX-2 text length must be a multiple of 128 in [128,1024]")
    index = json.loads((root / "model_index.json").read_text())
    if index.get("_class_name") != "LTX2Pipeline":
        raise ValueError("LTX-2 requires the joint LTX2Pipeline checkpoint layout")
    transformer = _config(root, "transformer")
    for key, value in {
        "num_layers": 48,
        "num_attention_heads": 32,
        "attention_head_dim": 128,
        "audio_num_attention_heads": 32,
        "audio_attention_head_dim": 64,
        "in_channels": 128,
        "audio_in_channels": 128,
        "caption_channels": 3840,
        "patch_size": 1,
        "patch_size_t": 1,
        "rope_type": "split",
    }.items():
        if transformer.get(key) != value:
            raise ValueError(f"Unsupported LTX-2 transformer {key}={transformer.get(key)!r}")
    text = _config(root, "text_encoder")["text_config"]
    if text["hidden_size"] != 3840 or text["num_hidden_layers"] != 48:
        raise ValueError("LTX-2 requires its Gemma 3 12B text encoder")
    connectors = _config(root, "connectors")
    if connectors["text_proj_in_factor"] != 49 or connectors["caption_channels"] != 3840:
        raise ValueError("Unsupported LTX-2 connector layout")

    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, LTX2VideoTransformer3DModel
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
    from transformers import Gemma3ForConditionalGeneration
    from .codecs import load_audio_decoder, load_video_decoder
    from .export import ConnectorsGraph, JointGraph, TextGraph

    torch.set_num_threads(8)
    latent_frames, latent_height, latent_width = (frames - 1) // 8 + 1, height // 32, width // 32
    video_tokens = latent_frames * latent_height * latent_width
    audio_tokens = round(frames / 24.0 * 25.0)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root, subfolder="scheduler", local_files_only=True
    )
    cfg = scheduler.config
    mu = cfg.base_shift + (cfg.max_shift - cfg.base_shift) * (
        (video_tokens - cfg.base_image_seq_len) / (cfg.max_image_seq_len - cfg.base_image_seq_len)
    )
    scheduler.set_timesteps(40, sigmas=np.linspace(1.0, 1.0 / 40, 40), mu=mu, device="cpu")
    writer.set_header(family="ltx2", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "height": height,
            "width": width,
            "num_frames": frames,
            "text_length": length,
            "video_tokens": video_tokens,
            "audio_tokens": audio_tokens,
            "fps": 24.0,
            "sigmas": scheduler.sigmas.tolist(),
            "timesteps": scheduler.timesteps.tolist(),
            "guidance_scale": 4.0,
            "sample_rate": 24000,
            "tensor_parallel_size": 1,
            "conditioning_batch_size": 2,
        },
    )
    writer.add_bytes("tokenizer.json", (root / "tokenizer" / "tokenizer.json").read_bytes())

    module = load_video_decoder(root, height, width, frames)
    _write_engine(
        writer,
        "video_decode.plan",
        module,
        (torch.zeros(1, video_tokens, 128),),
        ["video_latents"],
        ["frames"],
        request.verbose,
    )
    del module
    gc.collect()
    module = load_audio_decoder(root, audio_tokens)
    _write_engine(
        writer,
        "audio_decode.plan",
        module,
        (torch.zeros(1, audio_tokens, 128),),
        ["audio_latents"],
        ["pcm"],
        request.verbose,
    )
    del module
    gc.collect()
    module = ConnectorsGraph(
        LTX2TextConnectors.from_pretrained(
            root,
            subfolder="connectors",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        ),
        length,
        batch_size=2,
    )
    _write_engine(
        writer,
        "connectors.plan",
        module,
        (torch.zeros(2, length, 3840 * 49), torch.ones(2, length, dtype=torch.int32)),
        ["prompt_embeds", "attention_mask"],
        ["video_context", "audio_context", "text_mask"],
        request.verbose,
    )
    del module
    gc.collect()
    model = Gemma3ForConditionalGeneration.from_pretrained(
        root / "text_encoder",
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
    )
    module = TextGraph(model.model.language_model)
    del model
    # Gemma rounds each BF16 rotary product before adding them.
    _write_engine(
        writer,
        "text.plan",
        module,
        (torch.full((1, length), 2, dtype=torch.int32), torch.ones(1, length, dtype=torch.int32)),
        ["input_ids", "attention_mask"],
        ["prompt_embeds"],
        request.verbose,
        round_bf16_elementwise=True,
    )
    del module
    gc.collect()
    module = JointGraph(
        LTX2VideoTransformer3DModel.from_pretrained(
            root,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        ),
        latent_frames,
        latent_height,
        latent_width,
        audio_tokens,
        batch_size=2,
        timesteps=scheduler.timesteps,
    )
    _write_engine(
        writer,
        "joint.plan",
        module,
        (
            torch.zeros(2, video_tokens, 128),
            torch.zeros(2, audio_tokens, 128),
            torch.zeros(2, length, 3840),
            torch.zeros(2, length, 3840),
            torch.ones(2, length),
            torch.ones(2),
        ),
        [
            "video_latents",
            "audio_latents",
            "video_context",
            "audio_context",
            "text_mask",
            "timestep",
        ],
        ["video_velocity", "audio_velocity"],
        request.verbose,
        round_bf16_elementwise=True,
    )
