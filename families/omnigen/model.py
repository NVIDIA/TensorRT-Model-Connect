# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the OmniGen v1 denoiser and the two AutoencoderKL plans."""

import json
import math
from pathlib import Path

TEXT_TOKENS = 256
WIDTH = 3072
HEADS = 32

_TRANSFORMER = {
    "_class_name": "OmniGenTransformer2DModel",
    "in_channels": 4,
    "patch_size": 2,
    "hidden_size": WIDTH,
    "num_attention_heads": HEADS,
    "num_key_value_heads": HEADS,
    "intermediate_size": 8192,
    "num_layers": 32,
    "rms_norm_eps": 1e-5,
    "pad_token_id": 32000,
    "vocab_size": 32064,
    "pos_embed_max_size": 192,
    "time_step_dim": 256,
    "flip_sin_to_cos": True,
    "downscale_freq_shift": 0,
    "timestep_activation_fn": "silu",
    "max_position_embeddings": 131072,
    "original_max_position_embeddings": 4096,
    "rope_base": 10000,
}
_VAE = {
    "_class_name": "AutoencoderKL",
    "act_fn": "silu",
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 4,
    "block_out_channels": [128, 256, 512, 512],
    "layers_per_block": 2,
    "norm_num_groups": 32,
    "mid_block_add_attention": True,
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": True,
    "use_quant_conv": True,
    "scaling_factor": 0.13025,
    "shift_factor": None,
    "latents_mean": None,
    "latents_std": None,
}
_SCHEDULER = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "num_train_timesteps": 1,
    "shift": 1.0,
    "invert_sigmas": True,
    "use_dynamic_shifting": False,
    "use_karras_sigmas": False,
    "use_exponential_sigmas": False,
    "use_beta_sigmas": False,
}


def _profile(h, w):
    if h is None and w is None:
        return 512, 512
    if any(type(side) is not int or not 256 <= side <= 1024 or side % 16 for side in (h, w)):
        raise ValueError("OmniGen needs both profile sides in [256, 1024], divisible by 16")
    return h, w


def _unique_object(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"OmniGen JSON has duplicate field {key}")
        result[key] = value
    return result


def _read(root, path, expected):
    doc = json.loads((root / path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(doc, dict):
        raise ValueError(f"OmniGen expected an object in {path}")
    for key, value in expected.items():
        if key not in doc or type(doc[key]) is not type(value) or doc[key] != value:
            raise ValueError(f"OmniGen checkpoint has incompatible {path}:{key}")
    return doc


def _validate_checkpoint(root):
    _read(root, "model_index.json", {
        "_class_name": "OmniGenPipeline",
        "transformer": ["diffusers", "OmniGenTransformer2DModel"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "vae": ["diffusers", "AutoencoderKL"],
        "tokenizer": ["transformers", "LlamaTokenizerFast"],
    })
    config = _read(root, "transformer/config.json", _TRANSFORMER)
    _read(root, "vae/config.json", _VAE)
    scheduler = _read(root, "scheduler/scheduler_config.json", _SCHEDULER)
    if scheduler.get("stochastic_sampling", False) is not False or scheduler.get("shift_terminal") is not None:
        raise ValueError("OmniGen requires deterministic unshifted Euler sampling")
    rope = config["rope_scaling"]
    if not isinstance(rope, dict) or rope.get("type") != "su":
        raise ValueError("OmniGen requires Su rotary scaling")
    factors = [rope.get(key) for key in ("short_factor", "long_factor")]
    if any(not isinstance(row, list) or len(row) != WIDTH // HEADS // 2 or
           any(type(v) not in (float, int) or not math.isfinite(v) or not 0.1 <= v <= 1000 for v in row)
           for row in factors):
        raise ValueError("OmniGen has invalid rotary factors")
    return factors


def _build_component(writer, name, filename, define, verbose, *, bf16, quantization=None):
    import tensorrt as trt

    from .graph import Graph
    from .weights import Weights

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 2**30)
    quant = None
    if quantization is not None:
        from . import quantization as quantization_module

        quant = quantization_module.quant_context(quantization)
        quantization_module.configure_build(config)
    with Weights(filename, bf16=bf16) as weights:
        graph = Graph(network, weights, quant)
        define(graph)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build OmniGen {name}")
        with writer.open_section(name + ".plan") as section:
            section.write(memoryview(plan))


def build(request, writer):
    if (request.task, request.precision, request.backend) != ("images_text_to_image_edit", "bf16", "trt"):
        raise ValueError("OmniGen requires images_text_to_image_edit, bf16 and trt")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("OmniGen requires single-image, single-device builds")
    if request.dynamic_kv_cache:
        raise NotImplementedError("omnigen does not support dynamic_kv_cache")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8") or request.fp32_layers:
        raise ValueError("OmniGen supports quantization none or fp8 and no FP32 layer overrides")
    if (request.max_sequence_length not in (None, TEXT_TOKENS)
            or any(value is not None for value in (request.video_num_frames, request.mtp_seq_len, request.graph_transform))):
        raise ValueError("OmniGen requires its default graph and 256 non-image conditioning tokens")
    h, w = _profile(request.image_height, request.image_width)
    root = Path(request.model_dir)
    rope = _validate_checkpoint(root)
    from . import denoiser, vae
    from .tokenizer_asset import checked_tokenizer

    tokenizer = checked_tokenizer(root / "tokenizer/tokenizer.json")
    writer.set_header(family="omnigen", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {"height": h, "width": w, "rope": rope})
    vae_weights = root / "vae/diffusion_pytorch_model.safetensors"
    _build_component(writer, "encoder", vae_weights, lambda g: vae.build_encoder(g, h, w), request.verbose, bf16=False)
    _build_component(writer, "decoder", vae_weights, lambda g: vae.build_decoder(g, h, w), request.verbose, bf16=False)
    _build_component(writer, "denoiser", root / "transformer/diffusion_pytorch_model.safetensors",
                     lambda g: denoiser.build_network(g, h, w), request.verbose, bf16=True,
                     quantization=quantization)
