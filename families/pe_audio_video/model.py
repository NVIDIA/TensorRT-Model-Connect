# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Perception encoder audio-video and text TensorRT graphs.

With ``quantization="fp8"`` (FP16 only) the projections of the audio, vision, video and
fusion engines run as FP8 GEMMs; the text engine is unchanged. See ``quantization.py``.
"""

import json
import math
from pathlib import Path

import ml_dtypes  # noqa: F401 -- checkpoint NumPy dtype registration
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .audio import AudioGraph
from .vision import vision
from .temporal import video, fusion
from .text import text
from .quantization import quantize


PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16}
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def compile_engine(
    weights,
    c,
    mode,
    samples=96000,
    frames=2,
    capacity=64,
    debug=False,
    verbose=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    n = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    dtype = PRECISIONS[precision]
    # TF32 stays off: the DAC convolutions with TF32 inputs change a pure tone by about 20%.
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            # The fused gate/up dual-GEMM kernel does not take FP8 Q/DQ inputs.
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    av = c["audio_video_config"]
    if mode == "audio":
        audio_weights = {
            k[len("audio_model.") :]: v
            for k, v in weights.items()
            if k.startswith("audio_model.audio_encoder.")
        }
        g = AudioGraph(
            n,
            dict(audio_config=av["audio_config"]),
            audio_weights,
            samples,
            debug,
            dtype,
            None if quant is None else quant.strip("audio_model."),
        )
        g.build()
    else:
        g = Graph(n, weights, dtype, None if mode == "text" else quant)
        if mode == "vision":
            vision(g, av["video_config"]["vision_config"], frames, debug)
        elif mode == "video":
            video(g, av["video_config"], frames, debug)
        elif mode == "fusion":
            fusion(
                g,
                av,
                samples // math.prod(av["audio_config"]["dac_config"]["downsampling_ratios"]),
                frames,
                debug,
            )
        elif mode == "text":
            text(g, c["text_config"], capacity, debug)
        else:
            raise ValueError("pe_audio_video unknown engine")
    plan = builder.build_serialized_network(n, options)
    if plan is None:
        raise RuntimeError(f"pe_audio_video {mode} TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("pe_audio_video does not support dynamic_kv_cache")
    if (
        request.task != "audio_video_text_embedding"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError(
            "pe_audio_video requires FP16 or FP32 audio_video_text_embedding on TensorRT"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("pe_audio_video supports one clip without parallel sharding")
    if request.fp32_layers or request.mtp_seq_len is not None:
        raise NotImplementedError("pe_audio_video does not support precision overrides or MTP")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("pe_audio_video supports quantization fp8 or none")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("pe_audio_video FP8 quantization needs precision fp16")
    if request.max_sequence_length not in (None, 64):
        raise ValueError("pe_audio_video requires a 64-token text profile")
    if (
        request.image_height not in (None, 336)
        or request.image_width not in (None, 336)
        or request.video_num_frames not in (None, 2)
    ):
        raise ValueError("pe_audio_video requires two ordered 336x336 RGB frames")
    from transformers import PeAudioVideoConfig, PeAudioVideoProcessor

    root = Path(request.model_dir)
    c = PeAudioVideoConfig.from_pretrained(root, local_files_only=True).to_dict()
    if c["model_type"] != "pe_audio_video" or c["architectures"] != ["PeAudioVideoModel"]:
        raise ValueError("pe_audio_video requires the published audiovisual checkpoint")
    av = c["audio_video_config"]
    a = av["audio_config"]
    v = av["video_config"]
    t = c["text_config"]
    for config, layers in ((av, 6), (a, 28), (v, 4)):
        if (
            (
                config["hidden_size"],
                config["num_hidden_layers"],
                config["num_attention_heads"],
                config["num_key_value_heads"],
                config["head_dim"],
            )
            != (1792, layers, 14, 14, 128)
            or config["hidden_act"] != "silu"
            or config.get("attention_bias", False)
            or config["rope_parameters"]["rope_type"] != "default"
            or config["rope_parameters"]["rope_theta"] != 20000
        ):
            raise ValueError("pe_audio_video unsupported temporal encoder topology")
    dac = a["dac_config"]
    if (
        dac["sampling_rate"] != 48000
        or dac["downsampling_ratios"] != [2, 8, 10, 12]
        or dac["encoder_hidden_size"] != 64
        or dac["hidden_size"] != 1024
    ):
        raise ValueError("pe_audio_video unsupported DAC frontend")
    vision_config = v["vision_config"]
    if (
        vision_config["architecture"] != "vit_pe_core_large_patch14_336"
        or vision_config["num_classes"] != 1024
        or vision_config["model_args"]
    ):
        raise ValueError("pe_audio_video requires the published large vision encoder")
    if (
        t["model_type"] != "modernbert"
        or t["hidden_size"] != 1024
        or t["num_hidden_layers"] != 22
        or t["num_attention_heads"] != 16
        or t["vocab_size"] != 50368
        or t["hidden_activation"] != "gelu"
        or t["attention_bias"]
        or t["norm_bias"]
        or t["mlp_bias"]
        or t["cls_token_id"] != 50281
        or t["sep_token_id"] != 50282
        or t["pad_token_id"] != 50283
    ):
        raise ValueError("pe_audio_video unsupported ModernBERT topology")
    processor = PeAudioVideoProcessor.from_pretrained(
        root, trust_remote_code=False, local_files_only=True
    )
    audio_processor = processor.feature_extractor.to_dict()
    video_processor = processor.video_processor.to_dict()
    if (
        audio_processor["sampling_rate"] != 48000
        or audio_processor["hop_length"] != 1920
        or audio_processor["feature_size"] != 1
    ):
        raise ValueError("pe_audio_video requires mono 48 kHz PCM")
    if (
        video_processor["size"] != {"height": 336, "width": 336}
        or tuple(video_processor["image_mean"]) != (0.5, 0.5, 0.5)
        or tuple(video_processor["image_std"]) != (0.5, 0.5, 0.5)
        or video_processor["do_sample_frames"]
        or not video_processor["do_rescale"]
        or video_processor["rescale_factor"] != 1 / 255
        or not video_processor["do_normalize"]
    ):
        raise ValueError("pe_audio_video unsupported video preprocessing")
    description = json.loads(processor.tokenizer.backend_tokenizer.to_str())
    if (
        description["normalizer"] != {"type": "NFC"}
        or description["pre_tokenizer"]["type"] != "ByteLevel"
        or not description["pre_tokenizer"]["use_regex"]
        or description["pre_tokenizer"]["add_prefix_space"]
    ):
        raise ValueError("pe_audio_video requires the published byte BPE tokenizer")
    weights = load_file(str(root / "model.safetensors"))
    quant = quantize(weights, c) if request.quantization == "fp8" else None
    writer.set_header(family="pe_audio_video", task=request.task, backend=request.backend)
    for mode in ("audio", "vision", "video", "fusion", "text"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights,
                c,
                mode,
                verbose=request.verbose,
                precision=request.precision,
                quant=quant,
            ),
        )
    writer.add_json("tokenizer.json", description)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            sample_rate=48000,
            audio_samples=96000,
            audio_frames=50,
            num_frames=2,
            image_size=336,
            text_capacity=64,
            hidden_size=1792,
            dim=1024,
        ),
    )
