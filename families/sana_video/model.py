# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build native TensorRT plans for SANA-Video's prompt encoder, denoiser and VAE."""

import json
import math
from contextlib import ExitStack
from pathlib import Path


# Default positive-prompt instruction from Diffusers 0.39.0 SanaVideoPipeline.
# Copyright 2025 The HuggingFace Team and SANA-Video Team. Apache-2.0.
INSTRUCTION = "\n".join(
    (
        "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for video generation. Evaluate the level of detail in the user prompt:",
        "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, motion, and temporal relationships to create vivid and dynamic scenes.",
        "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
        "Here are examples of how to transform or refine prompts:",
        "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat slowly settling into a curled position, peacefully falling asleep on a warm sunny windowsill, with gentle sunlight filtering through surrounding pots of blooming red flowers.",
        "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps gradually lighting up, a diverse crowd of people in colorful clothing walking past, and a double-decker bus smoothly passing by towering glass skyscrapers.",
        "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
        "User Prompt: ",
    )
)


# Denoiser compute precisions; the Gemma 2 encoder is BF16 and the Wan decoder FP32.
PRECISIONS = ("bf16", "fp32")


def _json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path.name}")
    return value


def _same_json_value(actual, expected):
    if type(actual) is not type(expected) or actual != expected:
        return False
    if isinstance(expected, list):
        return all(_same_json_value(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(expected, dict):
        return all(_same_json_value(actual[key], value) for key, value in expected.items())
    return True


def _expect(config, expected):
    for key, value in expected.items():
        if key not in config or not _same_json_value(config[key], value):
            raise ValueError(f"SANA-Video configuration requires {key}={value!r}")


def _validate_latent_normalization(vae):
    import numpy as np

    for key in ("latents_mean", "latents_std"):
        values = vae.get(key)
        if not isinstance(values, list) or len(values) != 16:
            raise ValueError(f"SANA-Video requires sixteen VAE {key} values")
        if any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
            for x in values
        ):
            raise ValueError(f"SANA-Video VAE {key} must be finite")
    if min(vae["latents_std"]) <= 0:
        raise ValueError("SANA-Video VAE standard deviations must be positive")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        mean = np.asarray(vae["latents_mean"], dtype=np.float32)
        std = np.asarray(vae["latents_std"], dtype=np.float32)
        reciprocal = np.reciprocal(std)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("SANA-Video VAE normalization values must fit FP32")
    if not np.isfinite(reciprocal).all() or np.any(reciprocal < np.finfo(np.float32).tiny):
        raise ValueError("SANA-Video VAE reciprocal standard deviation must be normal in FP32")


def load_configs(root):
    index = _json(root / "model_index.json")
    _expect(
        index,
        {
            "_class_name": "SanaVideoPipeline",
            "transformer": ["diffusers", "SanaVideoTransformer3DModel"],
            "text_encoder": ["transformers", "Gemma2Model"],
            "vae": ["diffusers", "AutoencoderKLWan"],
            "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
        },
    )
    transformer = _json(root / "transformer" / "config.json")
    encoder = _json(root / "text_encoder" / "config.json")
    vae = _json(root / "vae" / "config.json")
    scheduler = _json(root / "scheduler" / "scheduler_config.json")
    _expect(
        transformer,
        {
            "in_channels": 16,
            "out_channels": 16,
            "patch_size": [1, 2, 2],
            "num_attention_heads": 20,
            "num_cross_attention_heads": 20,
            "attention_head_dim": 112,
            "cross_attention_head_dim": 112,
            "cross_attention_dim": 2240,
            "caption_channels": 2304,
            "num_layers": 20,
            "mlp_ratio": 3.0,
            "attention_bias": False,
            "guidance_embeds": False,
            "qk_norm": "rms_norm_across_heads",
            "norm_eps": 1e-6,
            "norm_elementwise_affine": False,
        },
    )
    _expect(
        encoder,
        {
            "model_type": "gemma2",
            "hidden_size": 2304,
            "num_hidden_layers": 26,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "query_pre_attn_scalar": 256,
            "attn_logit_softcapping": 50.0,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": 4096,
            "vocab_size": 256000,
            "attention_bias": False,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_activation": "gelu_pytorch_tanh",
        },
    )
    if encoder.get("rope_scaling") is not None:
        raise ValueError("SANA-Video Gemma encoder does not support RoPE scaling")
    _expect(
        vae,
        {
            "z_dim": 16,
            "base_dim": 96,
            "dim_mult": [1, 2, 4, 4],
            "num_res_blocks": 2,
            "temperal_downsample": [False, True, True],
            "scale_factor_spatial": 8,
            "scale_factor_temporal": 4,
            "is_residual": False,
            "out_channels": 3,
        },
    )
    _validate_latent_normalization(vae)
    _expect(
        scheduler,
        {
            "num_train_timesteps": 1000,
            "flow_shift": 8.0,
            "use_flow_sigmas": True,
            "algorithm_type": "dpmsolver++",
            "prediction_type": "flow_prediction",
            "solver_order": 2,
            "solver_type": "midpoint",
            "final_sigmas_type": "zero",
            "thresholding": False,
        },
    )
    return transformer, encoder, vae


def _validate_tokenizer(path, vocab_size):
    tokenizer = _json(path)
    model = tokenizer["model"]
    _expect(
        model,
        {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": True,
            "ignore_merges": False,
            "dropout": None,
            "fuse_unk": True,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
        },
    )
    _expect(
        tokenizer["normalizer"], {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
    )
    _expect(
        tokenizer["pre_tokenizer"],
        {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
    )
    post = tokenizer["post_processor"]
    _expect(
        post,
        {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
        },
    )
    _expect(post["special_tokens"]["<bos>"], {"ids": [2]})
    _expect(model["vocab"], {"<pad>": 0, "<bos>": 2, "<unk>": 3})
    indices = list(model["vocab"].values())
    if len(indices) != vocab_size or any(type(index) is not int for index in indices):
        raise ValueError("SANA-Video Gemma vocabulary must match the embedding table")
    if set(indices) != set(range(vocab_size)):
        raise ValueError("SANA-Video Gemma vocabulary must use unique contiguous ids")
    for item in tokenizer["added_tokens"]:
        _expect(item, {"lstrip": False, "rstrip": False, "single_word": False, "normalized": False})
        if not item["content"] or type(item["id"]) is not int or not 0 <= item["id"] < vocab_size:
            raise ValueError("SANA-Video Gemma added token id is out of embedding range")


class Weights:
    """Lazy per-tensor view across component safetensors files."""

    def __init__(self, directory, stack):
        from safetensors import safe_open

        self.readers = {}
        for file in sorted(directory.glob("*.safetensors")):
            reader = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            for key in reader.keys():
                if key in self.readers:
                    raise ValueError(f"duplicate weight {key} in {directory.name}")
                self.readers[key] = reader
        if not self.readers:
            raise ValueError(f"no safetensors found in {directory.name}")

    def shape(self, name):
        return tuple(self.readers[name].get_slice(name).get_shape())

    def __getitem__(self, name):
        return self.readers[name].get_tensor(name).float().numpy()

    def get(self, name):
        return self[name] if name in self.readers else None


def _write_plan(writer, root, section, component, precision, define, verbose, detailed=False):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    with ExitStack() as stack:
        result = define(graph, Weights(root / component, stack))
        config = builder.create_builder_config()
        config.builder_optimization_level = 2
        config.clear_flag(trt.BuilderFlag.TF32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        if detailed:
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"failed to build SANA-Video {section}")
        with writer.open_section(section) as output:
            output.write(memoryview(plan))
    return result


def _denoiser_quant(weights, config, quantization):
    if quantization is None:
        return None
    from .quantization import denoiser_quantization

    return denoiser_quantization(weights, config, quantization)


def _geometry(height, width, frames):
    height = 480 if height is None else height
    width = 832 if width is None else width
    frames = 81 if frames is None else frames
    if (
        any(side % 16 or not 16 <= side <= 832 for side in (height, width))
        or height * width > 480 * 832
    ):
        raise ValueError(
            "SANA-Video dimensions must be multiples of 16 within the 480p pixel budget"
        )
    if not 1 <= frames <= 121 or (frames - 1) % 4:
        raise ValueError("SANA-Video frame count must be 4k+1 in [1, 121]")
    return height, width, frames


def build(request, writer):
    precision = (request.precision or "bf16").lower()
    if (request.task, request.backend) != ("text_to_video", "trt") or precision not in PRECISIONS:
        raise ValueError(
            "SANA-Video requires text_to_video, TensorRT and bf16 or fp32 denoiser precision"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SANA-Video requires batch size 1, TP1 and CP1")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8") or request.fp32_layers:
        raise ValueError(
            "SANA-Video supports fp8 quantization only and no per-layer precision overrides"
        )
    if quantization is not None and precision != "bf16":
        raise ValueError("SANA-Video fp8 quantization requires precision=bf16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("sana_video does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("sana_video does not support mtp_seq_len")
    text_length = 300 if request.max_sequence_length is None else request.max_sequence_length
    if not 2 <= text_length <= 300:
        raise ValueError("SANA-Video text length must be in [2, 300]")

    from tokenizers import Tokenizer

    from .encoder import define_encoder
    from .transformer import define_transformer
    from .vae import define_vae

    height, width, frames = _geometry(
        request.image_height, request.image_width, request.video_num_frames
    )
    latent_shape = (1, 16, (frames - 1) // 4 + 1, height // 8, width // 8)
    root = Path(request.model_dir)
    transformer, encoder, vae = load_configs(root)
    tokenizer_file = root / "tokenizer" / "tokenizer.json"
    _validate_tokenizer(tokenizer_file, encoder["vocab_size"])
    with ExitStack() as stack:
        weights = Weights(root / "text_encoder", stack)
        if weights.shape("embed_tokens.weight") != (encoder["vocab_size"], encoder["hidden_size"]):
            raise ValueError("SANA-Video Gemma embedding table does not match the vocabulary")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    encoder_length = len(tokenizer.encode(INSTRUCTION).ids) + text_length - 2
    encoder_length = max(encoder_length, text_length)

    writer.set_header(family="sana_video", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_file.read_bytes())
    build_settings = (writer, root)
    _write_plan(
        *build_settings,
        "encoder.plan",
        "text_encoder",
        "bf16",
        lambda g, w: define_encoder(g, w, encoder, encoder_length),
        request.verbose,
    )
    _write_plan(
        *build_settings,
        "denoiser.plan",
        "transformer",
        precision,
        lambda g, w: define_transformer(
            g,
            w,
            transformer,
            latent_shape,
            text_length,
            _denoiser_quant(w, transformer, quantization),
        ),
        request.verbose,
        detailed=quantization is not None,
    )
    cache = _write_plan(
        *build_settings,
        "decoder_first.plan",
        "vae",
        "fp32",
        lambda g, w: define_vae(g, w, vae, latent_shape, True),
        request.verbose,
    )
    if frames > 1:
        next_cache = _write_plan(
            *build_settings,
            "decoder_next.plan",
            "vae",
            "fp32",
            lambda g, w: define_vae(g, w, vae, latent_shape, False),
            request.verbose,
        )
        if cache != next_cache:
            raise RuntimeError("SANA-Video decoder cache layouts disagree")
    writer.add_json(
        "runtime.json",
        {
            "height": height,
            "width": width,
            "frames": frames,
            "text_length": text_length,
            "encoder_length": encoder_length,
            "instruction": INSTRUCTION,
            "vae_cache": cache,
        },
    )
