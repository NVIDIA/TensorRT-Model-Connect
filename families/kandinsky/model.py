# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a Kandinsky 2.1 text-to-image bundle from safetensors."""

import json
from pathlib import Path

import numpy as np

from .checkpoint import resolve_prior


DIFFUSERS_WEIGHTS = "diffusion_pytorch_model.safetensors"
# KandinskyPipeline._encode_prompt uses 77 positions for both prompt branches.
DECODER_TEXT_LENGTH = 77


def _config(root, component=""):
    return json.loads((root / component / "config.json").read_text(encoding="utf-8"))


def _read_weights(path):
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as reader:
        weights = {
            name: reader.get_tensor(name)
            for name in reader.keys()
            if not name.endswith(".position_ids")
        }
    for name, tensor in weights.items():
        if tensor.dtype != np.float32:
            raise ValueError(f"Kandinsky requires FP32 weights: {path.name}/{name}")
    return weights


def _require_embedding_tables(path, expected):
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as reader:
        for name, shape in expected.items():
            table = reader.get_slice(name)
            if tuple(table.get_shape()) != shape or table.get_dtype() != "F32":
                raise ValueError(f"Kandinsky embedding {name} must be FP32 with shape {shape}")


def _require_profile(name, config, required, defaults=None):
    defaults = defaults or {}
    for key, expected in required.items():
        value = config.get(key, defaults.get(key))
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Unsupported Kandinsky {name} setting: {key}={value!r}")


def _scheduler_configs(root, prior):
    def read(path):
        return json.loads((path / "scheduler/scheduler_config.json").read_text(encoding="utf-8"))

    decoder = read(root)
    _require_profile(
        "decoder scheduler", decoder,
        {"_class_name": "DDIMScheduler", "num_train_timesteps": 1000, "beta_schedule": "linear",
         "prediction_type": "epsilon", "clip_sample": False, "thresholding": False,
         "set_alpha_to_one": False, "steps_offset": 1, "timestep_spacing": "leading",
         "rescale_betas_zero_snr": False, "trained_betas": None, "beta_start": 0.00085, "beta_end": 0.012},
        {"timestep_spacing": "leading", "rescale_betas_zero_snr": False,
         "thresholding": False, "prediction_type": "epsilon"},
    )
    _require_profile(
        "prior scheduler", read(prior),
        {"_class_name": "UnCLIPScheduler", "num_train_timesteps": 1000, "prediction_type": "sample",
         "clip_sample": True, "clip_sample_range": 10.0, "variance_type": "fixed_small_log",
         "beta_schedule": "squaredcos_cap_v2"},
        {"beta_schedule": "squaredcos_cap_v2", "variance_type": "fixed_small_log", "num_train_timesteps": 1000},
    )
    return decoder


def _write_component(writer, section, path, populate, verbose, dtype=None, fp8=None):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 1024**3)
    weights = _read_weights(path)
    # ``fp8`` maps the weights to the static activation scales of the FP8 convolutions.
    graph = Graph(network, weights, trt.float32 if dtype is None else dtype, fp8 and fp8(weights))
    if graph.fp8_scales:
        # Keep layer names in the plan so the FP8 kernels can be inspected.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    populate(graph)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build Kandinsky component {section}")
    with writer.open_section(section) as stream:
        stream.write(memoryview(plan))


def _runtime_sampling(prior_path, scheduler_config):
    # Keeping schedule tables in the bundle fixes runtime policy to the checkpoint.
    from safetensors import safe_open

    with safe_open(prior_path, framework="numpy") as prior:
        mean = prior.get_tensor("clip_mean").reshape(-1)
        std = prior.get_tensor("clip_std").reshape(-1)
    if any(t.dtype != np.float32 or t.size != 768 or not np.isfinite(t).all() for t in (mean, std)):
        raise ValueError("Kandinsky prior normalization must contain finite FP32 vectors of size 768")
    if np.any(std <= 0):
        raise ValueError("Kandinsky prior normalization standard deviations must be positive")
    grid = np.linspace(0.0, 1.0, 1001)
    cosine = np.cos((grid + 0.008) / 1.008 * np.pi / 2) ** 2
    prior_beta = np.minimum(1.0 - cosine[1:] / cosine[:-1], 0.999)
    decoder_beta = np.linspace(scheduler_config["beta_start"], scheduler_config["beta_end"], 1000)
    return {
        "embedding_mean": mean.tolist(),
        "embedding_std": std.tolist(),
        "prior_alphas": np.cumprod(1.0 - prior_beta).tolist(),
        "decoder_alphas": np.cumprod(1.0 - decoder_beta).tolist(),
    }


def build(request, writer):
    """Write an isolated multi-engine bundle serving the existing TextToImage Task."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky does not support dynamic_kv_cache")
    if request.task != "text_to_image" or request.backend != "trt":
        raise ValueError("Kandinsky supports only the TensorRT text_to_image Task")
    quantization_mode = request.quantization or "none"
    if request.precision not in ("fp16", "fp32") or quantization_mode not in ("none", "fp8"):
        raise ValueError("Kandinsky requires fp16 or FP32, optionally FP8 quantized")
    if quantization_mode == "fp8" and request.precision != "fp16":
        raise ValueError("Kandinsky FP8 quantization builds with precision fp16")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Kandinsky supports one image per request on one GPU")
    if any(
        (
            request.max_sequence_length is not None,
            request.video_num_frames is not None,
            request.fp32_layers,
            request.graph_transform is not None,
            request.mtp_seq_len is not None,
        )
    ):
        raise ValueError("Kandinsky uses fixed tokenizer lengths and no sequence, video or graph overrides")
    height = 512 if request.image_height is None else request.image_height
    width = 512 if request.image_width is None else request.image_width
    if any(type(side) is not int or side < 64 or side > 768 or side % 64 for side in (height, width)):
        raise ValueError("Kandinsky image dimensions must be multiples of 64 in [64, 768]")
    root = Path(request.model_dir)
    prior = resolve_prior()

    from .image_builder import build_movq, build_unet
    from .prior_builder import build_prior
    from .text_builder import build_decoder_text, build_prior_text, build_prior_zero_image
    from .tokenizer_assets import load_tokenizers

    decoder_text = _config(root, "text_encoder")
    prior_text = _config(prior, "text_encoder")
    prior_config = _config(prior, "prior")
    unet = _config(root, "unet")
    movq = _config(root, "movq")
    vision = _config(prior, "image_encoder")
    _require_profile(
        "decoder text", decoder_text,
        {"hidden_size": 1024, "numDims": 768, "vocab_size": 250002, "hidden_act": "gelu",
         "pad_token_id": 1, "type_vocab_size": 1, "position_embedding_type": "absolute"},
    )
    _require_profile(
        "prior text", prior_text,
        {"hidden_size": 768, "projection_dim": 768, "max_position_embeddings": 77,
         "vocab_size": 49408, "hidden_act": "quick_gelu", "eos_token_id": 2},
    )
    _require_profile("prior vision", vision, {"image_size": 224, "projection_dim": 768, "hidden_act": "quick_gelu"})
    _require_profile(
        "prior transformer", prior_config,
        {"embedding_dim": 768, "num_embeddings": 77, "additional_embeddings": 4, "norm_in_type": None,
         "embedding_proj_norm_type": None, "encoder_hid_proj_type": "linear", "added_emb_type": "prd",
         "time_embed_act_fn": "silu"},
        {"encoder_hid_proj_type": "linear", "added_emb_type": "prd", "time_embed_act_fn": "silu"},
    )
    _require_profile(
        "UNet", unet,
        {"in_channels": 4, "out_channels": 8, "encoder_hid_dim": 1024, "cross_attention_dim": 768,
         "act_fn": "silu", "addition_embed_type": "text_image", "encoder_hid_dim_type": "text_image_proj",
         "resnet_time_scale_shift": "scale_shift", "resnet_skip_time_act": False,
         "resnet_out_scale_factor": 1.0, "center_input_sample": False, "cross_attention_norm": None,
         "flip_sin_to_cos": True, "freq_shift": 0, "time_embedding_type": "positional",
         "only_cross_attention": False, "mid_block_only_cross_attention": None,
         "down_block_types": ["ResnetDownsampleBlock2D"] + ["SimpleCrossAttnDownBlock2D"] * 3,
         "up_block_types": ["SimpleCrossAttnUpBlock2D"] * 3 + ["ResnetUpsampleBlock2D"],
         "mid_block_type": "UNetMidBlock2DSimpleCrossAttn", "conv_in_kernel": 3, "conv_out_kernel": 3,
         "timestep_post_act": None, "time_embedding_act_fn": None, "class_embed_type": None,
         "time_cond_proj_dim": None},
    )
    _require_profile(
        "MoVQ", movq,
        {"norm_type": "spatial", "norm_num_groups": 32, "latent_channels": 4, "vq_embed_dim": 4,
         "out_channels": 3, "act_fn": "silu", "lookup_from_codebook": False, "mid_block_add_attention": True,
         "up_block_types": ["AttnUpDecoderBlock2D"] + ["UpDecoderBlock2D"] * 3},
        {"lookup_from_codebook": False, "mid_block_add_attention": True},
    )
    fp8 = None
    if quantization_mode == "fp8":
        from . import quantization

        quantization.require_calibrated(unet, height, width)

        def fp8(weights):
            return quantization.activation_scales(unet, height, width, weights)

    scheduler = _scheduler_configs(root, prior)
    source = prior / "prior" / DIFFUSERS_WEIGHTS
    sampling = _runtime_sampling(source, scheduler)
    decoder_length = DECODER_TEXT_LENGTH
    prior_length = prior_text["max_position_embeddings"]

    options = {
        "height": height,
        "width": width,
        "decoder_length": decoder_length,
        "decoder_text_width": decoder_text["hidden_size"],
        "prior_length": prior_length,
        "prior_text_width": prior_text["hidden_size"],
        "embedding_dim": prior_config["embedding_dim"],
        "vision_size": vision["image_size"],
        **sampling,
    }
    _require_embedding_tables(
        root / "text_encoder/model.safetensors",
        {
            "transformer.embeddings.word_embeddings.weight": (250002, 1024),
            "transformer.embeddings.position_embeddings.weight": (514, 1024),
            "transformer.embeddings.token_type_embeddings.weight": (1, 1024),
        },
    )
    _require_embedding_tables(
        prior / "text_encoder/model.safetensors",
        {"text_model.embeddings.token_embedding.weight": (49408, 768),
         "text_model.embeddings.position_embedding.weight": (77, 768)},
    )
    writer.set_header(family="kandinsky", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", options)
    decoder_tokenizer, prior_tokenizer = load_tokenizers(root, prior)
    if (
        len(decoder_tokenizer) != decoder_text["vocab_size"]
        or len(prior_tokenizer) != prior_text["vocab_size"]
    ):
        raise ValueError("Kandinsky tokenizer sizes do not match their text towers")
    writer.add_bytes("decoder_tokenizer.json", decoder_tokenizer.backend_tokenizer.to_str().encode())
    writer.add_bytes("prior_tokenizer.json", prior_tokenizer.backend_tokenizer.to_str().encode())

    import tensorrt as trt

    # fp16 runs the UNet and the MoVQ decoder in fp16. The prior stays FP32: its fp16 engine
    # moved the image embedding enough to change the images (LPIPS 0.021 against FP32). The text
    # towers and the zero-image CLIP encoder run five times per request and stay FP32.
    work_dtype = trt.float16 if request.precision == "fp16" else trt.float32
    components = (
        ("prior_text.plan", prior / "text_encoder/model.safetensors", lambda graph: build_prior_text(graph, prior_text)),
        ("prior_vision.plan", prior / "image_encoder/model.safetensors", lambda graph: build_prior_zero_image(graph, vision)),
        ("prior.plan", source, lambda graph: build_prior(graph, prior_config)),
        ("decoder_text.plan", root / "text_encoder/model.safetensors", lambda graph: build_decoder_text(graph, decoder_text, decoder_length)),
        (
            "unet.plan",
            root / "unet" / DIFFUSERS_WEIGHTS,
            lambda graph: build_unet(graph, unet, decoder_length, height // 8, width // 8),
            work_dtype,
            fp8,
        ),
        (
            "movq.plan",
            root / "movq" / DIFFUSERS_WEIGHTS,
            lambda graph: build_movq(graph, movq, height // 8, width // 8),
            work_dtype,
        ),
    )
    for section, path, populate, *extra in components:
        _write_component(writer, section, path, populate, request.verbose, *extra)
