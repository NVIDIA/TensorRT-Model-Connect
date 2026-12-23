# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the three engines used by the Marigold appearance Task.

The VAE encoder, the UNet and the VAE decoder compute in fp16 (the default) or FP32. Their
inputs and outputs are FP32 in both cases, so the runtime and the DDIM update do not change.
"""

import json
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata

from .support import describe

_UNET_CONFIG = {
    "_class_name": "UNet2DConditionModel",
    "act_fn": "silu",
    "addition_embed_type": None,
    "attention_head_dim": [5, 10, 20, 20],
    "attention_type": "default",
    "block_out_channels": [320, 640, 1280, 1280],
    "center_input_sample": False,
    "class_embed_type": None,
    "conv_in_kernel": 3,
    "conv_out_kernel": 3,
    "cross_attention_dim": 1024,
    "cross_attention_norm": None,
    "down_block_types": ["CrossAttnDownBlock2D"] * 3 + ["DownBlock2D"],
    "downsample_padding": 1,
    "dual_cross_attention": False,
    "encoder_hid_dim_type": None,
    "flip_sin_to_cos": True,
    "freq_shift": 0,
    "in_channels": 12,
    "layers_per_block": 2,
    "mid_block_type": "UNetMidBlock2DCrossAttn",
    "norm_eps": 1e-5,
    "norm_num_groups": 32,
    "num_attention_heads": None,
    "num_class_embeds": None,
    "only_cross_attention": False,
    "out_channels": 8,
    "resnet_out_scale_factor": 1.0,
    "resnet_skip_time_act": False,
    "resnet_time_scale_shift": "default",
    "reverse_transformer_layers_per_block": None,
    "time_cond_proj_dim": None,
    "time_embedding_act_fn": None,
    "time_embedding_dim": None,
    "time_embedding_type": "positional",
    "timestep_post_act": None,
    "transformer_layers_per_block": 1,
    "up_block_types": ["UpBlock2D"] + ["CrossAttnUpBlock2D"] * 3,
    "use_linear_projection": True,
}
_VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "in_channels": 3,
    "latent_channels": 4,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "norm_num_groups": 32,
    "out_channels": 3,
    "scaling_factor": 0.18215,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
}
_DDIM_CONFIG = {
    "_class_name": "DDIMScheduler",
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "beta_start": 0.00085,
    "clip_sample": False,
    "num_train_timesteps": 1000,
    "prediction_type": "v_prediction",
    "rescale_betas_zero_snr": True,
    "set_alpha_to_one": False,
    "steps_offset": 1,
    "thresholding": False,
    "timestep_spacing": "trailing",
    "trained_betas": None,
}


def _check_config(path, expected):
    def reject_duplicates(entries):
        config = {}
        for key, value in entries:
            if key in config:
                raise ValueError(f"Duplicate Marigold option {key} in {path.name}")
            config[key] = value
        return config

    def matches(value, expected_value):
        if type(value) is not type(expected_value):
            return False
        if isinstance(expected_value, list):
            return len(value) == len(expected_value) and all(
                matches(item, target) for item, target in zip(value, expected_value, strict=True)
            )
        return value == expected_value

    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)
    if not isinstance(config, dict):
        raise ValueError(f"Expected an object in {path}")
    for name, value in expected.items():
        if name not in config or not matches(config[name], value):
            raise ValueError(f"Unsupported Marigold option {name} in {path.name}")
    return config


def _weight_shapes(component, config, *, legacy_vae=False):
    import torch

    with torch.device("meta"):
        expected = {name: tuple(value.shape) for name, value in component.from_config(config).state_dict().items()}
    if legacy_vae:
        # The pinned AutoencoderKL stores the original LDM attention names.
        prefixes = ("encoder.mid_block.attentions.0", "decoder.mid_block.attentions.0")
        for prefix in prefixes:
            for current, legacy in (("to_q", "query"), ("to_k", "key"), ("to_v", "value"), ("to_out.0", "proj_attn")):
                for suffix in ("weight", "bias"):
                    expected[f"{prefix}.{legacy}.{suffix}"] = expected.pop(f"{prefix}.{current}.{suffix}")
    return expected


def _weights(path, expected):
    import numpy as np
    from safetensors import safe_open

    weights = {}
    with safe_open(str(path), framework="numpy") as checkpoint:
        actual_names = set(checkpoint.keys())
        if missing := expected.keys() - actual_names:
            raise ValueError(f"{path.name}: missing weight {min(missing)}")
        if unknown := actual_names - expected.keys():
            raise ValueError(f"{path.name}: unexpected weight {min(unknown)}")
        for name, shape in expected.items():
            tensor = checkpoint.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"{path.name}: invalid weight shape or dtype for {name}")
        for name in expected:
            value = checkpoint.get_tensor(name)
            if not np.isfinite(value).all():
                raise ValueError(f"{path.name}: nonfinite weight {name}")
            weights[name] = value
    return weights


def _empty_conditioning(model_dir):
    import torch
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    ids = tokenizer("", padding="do_not_pad", truncation=True, return_tensors="pt").input_ids
    if tuple(ids.shape) != (1, 2):
        raise ValueError("Marigold requires two tokens for the empty condition")
    encoder, loading = CLIPTextModel.from_pretrained(
        model_dir / "text_encoder", local_files_only=True, use_safetensors=True, dtype=torch.float32,
        output_loading_info=True,
    )
    # The original checkpoint stores a position-index buffer that CLIP now creates itself.
    unexpected = set(loading.get("unexpected_keys", ())) - {"text_model.embeddings.position_ids"}
    errors = {
        key: loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs") if loading.get(key)
    }
    if unexpected or errors:
        raise ValueError(f"Invalid Marigold CLIP checkpoint: unexpected={sorted(unexpected)}, {errors}")
    encoder.eval()
    with torch.inference_mode():
        embedding = encoder(ids).last_hidden_state.numpy()
    if embedding.shape != (1, 2, 1024) or not torch.isfinite(torch.from_numpy(embedding)).all():
        raise ValueError("Invalid empty CLIP conditioning")
    return embedding


def _compile(populate, inputs, outputs, verbose, configure=None):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    populate(network)
    for count, get, expected in (
        (network.num_inputs, network.get_input, inputs),
        (network.num_outputs, network.get_output, outputs),
    ):
        actual = {get(i).name: (tuple(get(i).shape), get(i).dtype) for i in range(count)}
        if actual != {name: (shape, trt.float32) for name, shape in expected.items()}:
            raise ValueError(f"Invalid Marigold engine tensor contract: {actual}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if configure is not None:
        configure(config)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Marigold TensorRT build failed")
    return bytes(plan)


_WORK_TYPES = ("fp16", "fp32")


def _write_vae(writer, model_dir, geometry, shapes, work_type, verbose):
    from . import vae

    height, width = geometry
    image = (1, 3, height, width)
    latent = (1, 4, height // 8, width // 8)
    vae_weights = _weights(model_dir / "vae" / "diffusion_pytorch_model.safetensors", shapes)
    writer.add_bytes(
        "encoder.plan",
        _compile(
            lambda n: vae.encode(n, vae_weights, height, width, work_type),
            {"image": image}, {"latent": latent}, verbose,
        ),
    )
    writer.add_bytes(
        "decoder.plan",
        _compile(
            lambda n: vae.decode(n, vae_weights, height, width, work_type),
            {"latent": latent}, {"image": image}, verbose,
        ),
    )


def build(request, writer):
    if request.task != "images_text_to_image_edit":
        raise ValueError("Marigold supports only images_text_to_image_edit")
    if request.precision not in _WORK_TYPES or request.backend != "trt":
        raise ValueError("Marigold requires fp16 or fp32 and the TensorRT backend")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8") or request.fp32_layers:
        raise ValueError("Marigold supports quantization none or fp8 and no FP32 layer overrides")
    if quantization == "fp8" and request.precision != "fp16":
        raise ValueError("Marigold FP8 quantization requires precision fp16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Marigold requires a batch of one on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("marigold does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("marigold does not support max_prefill_tokens")
    if any(
        value is not None
        for value in (request.max_sequence_length, request.video_num_frames, request.graph_transform, request.mtp_seq_len)
    ):
        raise ValueError("Marigold does not support sequence, video, graph transform or cache options")
    dimensions = tuple(768 if value is None else value for value in (request.image_height, request.image_width))
    if any(type(value) is not int or value < 64 or value > 768 or value % 64 for value in dimensions):
        raise ValueError("Marigold image sides must be multiples of 64 in [64, 768]")
    height, width = dimensions
    model_dir = Path(request.model_dir)
    metadata = load_model_metadata(model_dir)
    if describe(metadata) is None:
        raise ValueError("Expected a Marigold Intrinsics appearance checkpoint")
    if quantization == "fp8":
        from . import quantization as quantization_module

        # Fail before any engine is built when the scale table is missing.
        quantization_module.load_activation_scales()
    unet_config = _check_config(model_dir / "unet" / "config.json", _UNET_CONFIG)
    # Diffusers defaults the middle block to unit residual scale.
    mid_block_scale = unet_config.get("mid_block_scale_factor", 1)
    if type(mid_block_scale) not in (int, float) or mid_block_scale != 1:
        raise ValueError("Unsupported Marigold option mid_block_scale_factor in config.json")
    if unet_config.get("encoder_hid_dim") is not None:
        raise ValueError("Unsupported Marigold option encoder_hid_dim in config.json")
    vae_config = _check_config(model_dir / "vae" / "config.json", _VAE_CONFIG)
    _check_config(model_dir / "scheduler" / "scheduler_config.json", _DDIM_CONFIG)
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

    import tensorrt as trt

    from . import unet

    work_type = trt.float16 if request.precision == "fp16" else trt.float32
    ddim = DDIMScheduler.from_pretrained(model_dir, subfolder="scheduler", local_files_only=True)
    alphas = ddim.alphas_cumprod.tolist()
    schedules = []
    for steps in range(1, 51):
        ddim.set_timesteps(steps)
        schedules.append(ddim.timesteps.tolist())
    latent_h, latent_w = height // 8, width // 8
    writer.set_header(family="marigold", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", {"height": height, "width": width, "alphas": alphas, "timesteps": schedules})
    vae_shapes = _weight_shapes(AutoencoderKL, vae_config, legacy_vae=True)
    _write_vae(writer, model_dir, (height, width), vae_shapes, work_type, request.verbose)
    context = _empty_conditioning(model_dir)
    unet_shapes = _weight_shapes(UNet2DConditionModel, unet_config)
    unet_weights = _weights(model_dir / "unet" / "diffusion_pytorch_model.safetensors", unet_shapes)
    quant = configure = None
    if quantization == "fp8":
        quant = quantization_module.unet_quant_context(unet_weights, quantization=quantization)
        configure = quantization_module.configure_build
    writer.add_bytes(
        "unet.plan",
        _compile(
            lambda n: unet.populate(n, unet_weights, latent_h, latent_w, context, work_type, quant),
            {"sample": (1, 12, latent_h, latent_w), "timestep": (1, 1)},
            {"velocity": (1, 8, latent_h, latent_w)},
            request.verbose,
            configure,
        ),
    )
