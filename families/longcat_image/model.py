# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the five strongly typed plans for one LongCat-Image-Edit profile."""

import json
from contextlib import ExitStack
from pathlib import Path

from .quantization import SUPPORTED, nvfp4_names, recipe


_PREFIX = (
    "<|im_start|>system\nAs an image editing expert, first analyze the content and attributes of the input "
    "image(s). Then, based on the user's editing instructions, clearly and precisely determine how to modify "
    "the given image(s), ensuring that only the specified parts are altered and all other aspects remain "
    "consistent with the original(s).<|im_end|>\n<|im_start|>user\n<|vision_start|>"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def _same(actual, expected):
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected, strict=True))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same(actual[k], v) for k, v in expected.items())
    return actual == expected


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result

def _checked_json(root, path, expected, defaults=None):
    with (root / path).open(encoding="utf-8") as source:
        config = json.load(source, object_pairs_hook=_unique_object)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must be a JSON object")
    for key, value in expected.items():
        default = defaults.get(key) if defaults is not None else None
        if not _same(config.get(key, default), value):
            raise ValueError(f"{path}: unsupported {key}")
    return config


def _validate_checkpoint(root):
    _checked_json(root, "model_index.json", {
        "_class_name": "LongCatImageEditPipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
        "text_processor": ["transformers", "Qwen2VLProcessor"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "LongCatImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    })
    _checked_json(root, "transformer/config.json", {
        "attention_head_dim": 128, "in_channels": 64, "joint_attention_dim": 3584, "num_attention_heads": 24,
        "num_layers": 10, "num_single_layers": 20, "patch_size": 1, "pooled_projection_dim": 3584,
        "axes_dims_rope": [16, 56, 56], "guidance_embeds": False,
    }, {"axes_dims_rope": [16, 56, 56], "guidance_embeds": False})
    _checked_json(root, "text_encoder/config.json", {
        "model_type": "qwen2_5_vl", "hidden_act": "silu", "hidden_size": 3584, "intermediate_size": 18944,
        "num_attention_heads": 28, "num_hidden_layers": 28, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0, "use_sliding_window": False, "vocab_size": 152064,
        "image_token_id": 151655, "vision_start_token_id": 151652,
        "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
        "rope_parameters": None, "text_config": None,
        "vision_config": {
            "depth": 32, "hidden_act": "silu", "hidden_size": 1280, "intermediate_size": 3420,
            "num_heads": 16, "in_chans": 3, "out_hidden_size": 3584, "patch_size": 14,
            "spatial_merge_size": 2, "spatial_patch_size": 14, "window_size": 112,
            "fullatt_block_indexes": [7, 15, 23, 31], "temporal_patch_size": 2, "tokens_per_second": 2,
        },
    })
    _checked_json(root, "vae/config.json", {
        "act_fn": "silu", "block_out_channels": [128, 256, 512, 512], "in_channels": 3, "latent_channels": 16,
        "layers_per_block": 2, "mid_block_add_attention": True, "norm_num_groups": 32, "out_channels": 3,
        "scaling_factor": 0.3611, "shift_factor": 0.1159, "use_post_quant_conv": False, "use_quant_conv": False,
        "latents_mean": None, "latents_std": None,
        "down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4,
    })
    _checked_json(root, "scheduler/scheduler_config.json", {
        "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 4096, "max_shift": 1.15,
        "num_train_timesteps": 1000, "use_dynamic_shifting": True, "time_shift_type": "exponential",
        "shift_terminal": None, "invert_sigmas": False, "use_karras_sigmas": False, "use_exponential_sigmas": False,
        "use_beta_sigmas": False, "stochastic_sampling": False,
    }, {
        "time_shift_type": "exponential", "invert_sigmas": False, "use_karras_sigmas": False,
        "use_exponential_sigmas": False, "use_beta_sigmas": False, "stochastic_sampling": False,
    })
    _checked_json(root, "text_processor/preprocessor_config.json", {
        "image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
        "min_pixels": 3136, "max_pixels": 12845056,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "do_normalize": True, "do_rescale": True, "do_resize": True, "rescale_factor": 1 / 255, "resample": 3,
    }, {"do_normalize": True, "do_rescale": True, "do_resize": True, "rescale_factor": 1 / 255, "resample": 3})

    _checked_json(root, "tokenizer/tokenizer_config.json", {
        "tokenizer_class": "Qwen2Tokenizer", "padding_side": "right", "pad_token": "<|endoftext|>",
        "add_prefix_space": False, "split_special_tokens": False, "add_bos_token": False, "add_eos_token": False,
    }, {
        "padding_side": "right", "add_prefix_space": False, "split_special_tokens": False,
        "add_bos_token": False, "add_eos_token": False,
    })

def _tokenizer(root):
    from tokenizers import Tokenizer

    from .tokenizer_asset import check_tokenizer_ids, check_tokenizer_layout

    document = (root / "tokenizer/tokenizer.json").read_bytes()
    raw = json.loads(document, object_pairs_hook=_unique_object)
    check_tokenizer_layout(raw)
    check_tokenizer_ids(raw, 152064)
    tokenizer = Tokenizer.from_buffer(document)
    added = raw.get("added_tokens", [])
    if any(tokenizer.token_to_id(item["content"]) != item["id"] for item in added):
        raise ValueError("LongCat tokenizer added IDs disagree with the reference")
    prefix = tokenizer.encode(_PREFIX, add_special_tokens=False).ids
    suffix = tokenizer.encode(_SUFFIX, add_special_tokens=False).ids
    if (not 1 <= len(prefix) <= 128 or prefix[-1] != 151652 or not 1 <= len(suffix) <= 128
            or tokenizer.token_to_id("<|image_pad|>") != 151655
            or tokenizer.token_to_id("<|endoftext|>") != 151643
            or tokenizer.token_to_id("<|vision_end|>") != 151653
            or max(tokenizer.get_vocab().values()) >= 152064):
        raise ValueError("LongCat tokenizer does not match the text encoder's control tokens or vocabulary")
    return document, prefix, suffix


def _optimization_level(name):
    # The denoiser runs twice per sampling step; level 3 finds faster kernels for it with
    # identical output. The other plans run once per request and keep the quicker level-1 build.
    return 3 if name == "denoiser" else 1


def _build_component(writer, name, directory, define, verbose, fp8_scales=None, nvfp4=()):
    import tensorrt as trt

    from .graph import Graph
    from .weights import Weights

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = _optimization_level(name)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 * 2**30)
    if fp8_scales:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    with ExitStack() as readers:
        graph = Graph(network, Weights(directory, readers), fp8_scales, nvfp4)
        define(graph)
        if unused := sorted(set(graph.fp8_scales) - graph.fp8_used):
            raise RuntimeError(f"LongCat {name} plan left {len(unused)} FP8 projections unused, e.g. {unused[:3]}")
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build the LongCat {name} plan")
        with writer.open_section(name + ".plan") as section:
            section.write(memoryview(plan))


def build(request, writer):
    if request.task != "images_text_to_image_edit" or request.precision != "bf16" or request.backend != "trt":
        raise ValueError("LongCat requires images_text_to_image_edit, bf16 and trt")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("LongCat requires single-image, single-device builds")
    if request.dynamic_kv_cache:
        raise NotImplementedError("longcat_image does not support dynamic_kv_cache")
    if request.quantization not in (None, "none", *SUPPORTED) or request.fp32_layers:
        raise ValueError("LongCat supports quantization fp8, nvfp4 or none and no selected FP32 layers")
    if request.video_num_frames is not None or request.mtp_seq_len is not None or request.graph_transform is not None:
        raise ValueError("LongCat does not support video, MTP or graph transforms")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("longcat_image does not support max_prefill_tokens")
    if request.max_sequence_length not in (None, 512):
        raise ValueError("LongCat uses a 512-token instruction region")
    if (request.image_height is None) != (request.image_width is None):
        raise ValueError("specify both LongCat image dimensions, or omit both")
    height, width = request.image_height or 1024, request.image_width or 1024
    if (any(type(v) is not int or not 512 <= v <= 2048 or v % 16 for v in (height, width))
            or not 4096 <= height * width // 256 <= 4224):
        raise ValueError("LongCat requires a near-megapixel profile with sides divisible by 16 in [512, 2048]")
    root = Path(request.model_dir)
    _validate_checkpoint(root)
    tokenizer, prefix, suffix = _tokenizer(root)

    from . import conditioning, denoiser, vae

    # The BF16 denoiser weights are quantized while its plan is built; the calibrated
    # activation scales come from the family (see quantization.py).
    fp8_scales, nvfp4 = None, ()
    if request.quantization in SUPPORTED:
        fp8_scales = recipe(json.loads((root / "transformer/config.json").read_text(encoding="utf-8")))
        if request.quantization == "nvfp4":
            nvfp4 = nvfp4_names(fp8_scales)

    vision_h, vision_w = (round(side / 56) * 28 for side in (height, width))
    vision_length = (vision_h // 28) * (vision_w // 28)
    text_length = vision_length + 2 + 512
    total_length = len(prefix) + vision_length + 1 + 512 + len(suffix)
    writer.set_header(family="longcat_image", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {
        "height": height, "width": width, "prefix": prefix, "suffix": suffix,
        "vision_height": vision_h, "vision_width": vision_w,
    })
    components = (
        ("vision", "text_encoder", lambda g: conditioning.build_vision(g, vision_h, vision_w)),
        ("text", "text_encoder", lambda g: conditioning.build_text(g, total_length, len(prefix), vision_length,
                                                                     len(suffix))),
        ("denoiser", "transformer", lambda g: denoiser.build_network(g, height, width, text_length)),
        ("encoder", "vae", lambda g: vae.build_encoder(g, height, width)),
        ("decoder", "vae", lambda g: vae.build_decoder(g, height, width)),
    )
    for name, directory, define in components:
        _build_component(writer, name, root / directory, define, request.verbose,
                         *((fp8_scales, nvfp4) if name == "denoiser" else ()))
