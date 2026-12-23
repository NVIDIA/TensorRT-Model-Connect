# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one fixed-resolution JoyImage editing bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_PREFIX = (
    "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|>"
)
_IMAGE_TOKEN = "<|image_pad|>"
_PROMPT_START = "<|vision_end|>"
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
_DROPPED = 34
_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_BUCKETS = frozenset(
    {
        (512, 1792),
        (512, 1856),
        (512, 1920),
        (512, 1984),
        (512, 2048),
        (576, 1600),
        (576, 1664),
        (576, 1728),
        (576, 1792),
        (640, 1472),
        (640, 1536),
        (640, 1600),
        (704, 1344),
        (704, 1408),
        (704, 1472),
        (768, 1216),
        (768, 1280),
        (768, 1344),
        (832, 1152),
        (832, 1216),
        (896, 1088),
        (896, 1152),
        (960, 1024),
        (960, 1088),
        (1024, 960),
        (1024, 1024),
        (1088, 896),
        (1088, 960),
        (1152, 832),
        (1152, 896),
        (1216, 768),
        (1216, 832),
        (1280, 768),
        (1344, 704),
        (1344, 768),
        (1408, 704),
        (1472, 640),
        (1472, 704),
        (1536, 640),
        (1600, 576),
        (1600, 640),
        (1664, 576),
        (1728, 576),
        (1792, 512),
        (1792, 576),
        (1856, 512),
        (1920, 512),
        (1984, 512),
        (2048, 512),
    }
)


def _scheduler(root: Path) -> tuple[int, float]:
    from struct import pack, unpack

    from .weights import finite_number, positive_int, read_json

    cfg = read_json(root / "scheduler" / "scheduler_config.json")
    if cfg.get("_class_name") != "FlowMatchEulerDiscreteScheduler" or any(
        cfg.get(key)
        for key in (
            "use_dynamic_shifting",
            "use_beta_sigmas",
            "use_exponential_sigmas",
            "use_karras_sigmas",
            "invert_sigmas",
            "stochastic_sampling",
            "shift_terminal",
        )
    ):
        raise ValueError("JoyImage requires deterministic FlowMatch Euler with a fixed shift")
    train_steps = positive_int(cfg["num_train_timesteps"], "num_train_timesteps")
    shift = finite_number(cfg["shift"], "shift", positive=True)
    steps = 40
    if train_steps < steps:
        raise ValueError("invalid FlowMatch Euler scheduler parameters")

    def shifted(sigma: float) -> float:
        numerator = shift * sigma
        return unpack("f", pack("f", numerator / ((1.0 - sigma) + numerator)))[0]

    minimum = shifted(1.0 / train_steps)
    sigmas = [
        shifted((1.0 - fraction) + minimum * fraction)
        for fraction in (i / (steps - 1) for i in range(steps))
    ]
    if sigmas[0] != 1.0 or not all(a > b for a, b in zip(sigmas, [*sigmas[1:], 0.0], strict=True)):
        raise ValueError("default FlowMatch Euler sigmas must decrease from one to zero")
    return train_steps, shift


def _validate_tokenizer_model(model: dict, added: list) -> None:
    from tokenizers.pre_tokenizers import ByteLevel

    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix") not in (None, "")
        or any(
            model.get(key) is not None and model[key] is not False
            for key in (
                "ignore_merges",
                "fuse_unk",
                "byte_fallback",
            )
        )
    ):
        raise ValueError("unsupported JoyImage tokenizer model options")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or set(ByteLevel.alphabet()).difference(vocab):
        raise ValueError("JoyImage BPE vocabulary must contain every ByteLevel base symbol")
    merges = model["merges"]
    if not isinstance(merges, list) or any(
        not isinstance(rule, list) or len(rule) != 2 or any(type(part) is not str for part in rule)
        for rule in merges
    ):
        raise ValueError("JoyImage BPE merges must be token pairs")
    if len({tuple(rule) for rule in merges}) != len(merges):
        raise ValueError("JoyImage BPE merge pairs must be unique")
    if not isinstance(added, list) or any(
        not isinstance(token, dict)
        or type(token.get("normalized", False)) is not bool
        or any(
            token.get(key) is not None and token[key] is not False
            for key in (
                "single_word",
                "lstrip",
                "rstrip",
            )
        )
        for token in added
    ):
        raise ValueError("unsupported JoyImage added-token options")


def _prompt_layout(root: Path, image_tokens: int, vocab_size: int, sequence: int | None):
    from tokenizers import Tokenizer

    tokenizer_data = (root / "processor" / "tokenizer.json").read_bytes()
    spec = json.loads(tokenizer_data)
    if spec.get("padding") is not None or spec.get("truncation") is not None:
        raise ValueError("JoyImage tokenizer must disable padding and truncation")
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    pretokenizer = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": _SPLIT_PATTERN},
                "behavior": "Isolated",
                "invert": False,
            },
            byte_level,
        ],
    }
    if (
        spec.get("version") != "1.0"
        or spec.get("normalizer") != {"type": "NFC"}
        or spec.get("pre_tokenizer") != pretokenizer
        or spec.get("decoder") != byte_level
        or spec.get("post_processor") != byte_level
    ):
        raise ValueError("JoyImage requires the checkpoint's NFC ByteLevel BPE tokenizer")
    _validate_tokenizer_model(spec["model"], spec.get("added_tokens", []))
    tokenizer = Tokenizer.from_str(tokenizer_data.decode("utf-8"))
    template = _PREFIX + _IMAGE_TOKEN + _PROMPT_START + _SUFFIX
    ids = tokenizer.encode(template, add_special_tokens=False).ids
    image_id = tokenizer.token_to_id(_IMAGE_TOKEN)
    pad_id = tokenizer.token_to_id("<|endoftext|>")
    vocab = tokenizer.get_vocab()
    if (
        image_id is None
        or pad_id is None
        or ids.count(image_id) != 1
        or max(vocab.values()) >= vocab_size
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("the JoyImage processor tokenizer does not match the model")
    image_start = ids.index(image_id)
    empty_sequence = len(ids) + image_tokens - 1
    sequence = empty_sequence + 256 if sequence is None else sequence
    if image_start < _DROPPED or not empty_sequence <= sequence <= _DROPPED + 4096:
        raise ValueError(f"max_sequence_length must be in [{empty_sequence}, {_DROPPED + 4096}]")
    prompt_byte_limit = 8 * sequence * max(len(token.encode("utf-8")) for token in vocab)
    if not 1 <= prompt_byte_limit <= 64 << 20:
        raise ValueError("JoyImage tokenizer tokens exceed the supported size")
    return tokenizer_data, {
        "sequence": sequence,
        "dropped_prefix": _DROPPED,
        "image_start": image_start,
        "image_tokens": image_tokens,
        "image_id": image_id,
        "pad_id": pad_id,
        "vocab_size": vocab_size,
        # Before NFC, one normalized scalar can occupy several decomposed
        # code points. Leave enough room for that expansion in the byte guard.
        "prompt_byte_limit": prompt_byte_limit,
        "prompt_prefix": _PREFIX + _IMAGE_TOKEN + _PROMPT_START,
        "prompt_suffix": _SUFFIX,
    }


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Serialize the conditioner, two VAE plans and the base JoyImage transformer."""
    if (request.task, request.backend, request.precision) != (
        "images_text_to_image_edit",
        "trt",
        "bf16",
    ):
        raise ValueError(
            "JoyImage requires task=images_text_to_image_edit, backend=trt, precision=bf16"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("JoyImage supports batch size 1 on one device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("joyimage does not support dynamic_kv_cache")
    if (
        request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("JoyImage does not support video, MTP or precision overrides")
    quantization = request.quantization or "none"
    if quantization not in {"none", "fp8"}:
        raise ValueError(f"JoyImage quantization must be none or fp8, got {quantization!r}")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("joyimage does not support max_prefill_tokens")
    if (request.image_height is None) != (request.image_width is None):
        raise ValueError("specify both image_height and image_width")
    height, width = request.image_height or 1024, request.image_width or 1024
    if (height, width) not in _BUCKETS:
        raise ValueError("JoyImage dimensions must match a checkpoint resolution bucket")
    root = Path(request.model_dir)
    train_steps, shift = _scheduler(root)

    import tensorrt as trt

    from . import dit, text, trt_ops as ops, vae, vision
    from .weights import read_json

    vision_config = vision.load_config(root / "text_encoder")
    text_config = text.load_config(root / "text_encoder")
    vae_config = vae.load_config(root / "vae")
    dit_config = dit.load_config(root / "transformer")
    fp8_scales = None
    if quantization == "fp8":
        from .quantization import load_activation_scales

        fp8_scales = load_activation_scales(dit_config)
    scale = vae_config.spatial_scale
    if (
        vision_config.output != text_config.hidden
        or text_config.hidden != dit_config.text_dim
        or vae_config.z_dim != dit_config.channels
        or height % (2 * scale)
        or width % (2 * scale)
    ):
        raise ValueError("JoyImage checkpoint components have incompatible dimensions")
    processor = read_json(root / "processor" / "preprocessor_config.json")
    if (
        processor.get("patch_size") != vision_config.patch
        or processor.get("merge_size") != vision_config.merge
        or processor.get("temporal_patch_size") != vision_config.temporal_patch
        or processor.get("image_mean") != [0.5] * 3
        or processor.get("image_std") != [0.5] * 3
        or not processor.get("do_rescale")
        or not processor.get("do_normalize")
        or processor.get("rescale_factor") != 1 / 255
    ):
        raise ValueError("unsupported JoyImage processor configuration")
    patch_stride = vision_config.patch * vision_config.merge
    grid_h, grid_w = height // patch_stride, width // patch_stride
    tokenizer, prompt = _prompt_layout(
        root,
        grid_h * grid_w,
        text_config.vocab_size,
        request.max_sequence_length,
    )
    text_tokens = prompt["sequence"] - prompt["dropped_prefix"]
    writer.set_header(family="joyimage", task=request.task, backend=request.backend)
    with writer.open_section("conditioner.plan") as output:
        graph = ops.create_graph(
            verbose=bool(request.verbose),
            workspace_bytes=4 << 30,
            optimization_level=3,
        )
        image = graph.network.add_input("image", ops.FP32, (1, 3, height, width))
        ids = graph.network.add_input("input_ids", trt.int32, (prompt["sequence"],))
        visual, deepstack = vision.build_layers(graph, image, root / "text_encoder", vision_config)
        hidden = text.build_layers(
            graph,
            root / "text_encoder",
            text_config,
            ids,
            prompt["image_start"],
            grid_h,
            grid_w,
            visual,
            deepstack,
            prompt["dropped_prefix"],
        )
        hidden = ops.cast(graph, hidden, ops.FP32)
        hidden.name = "text_hidden"
        graph.network.mark_output(hidden)
        output.write(memoryview(ops.serialize(graph, "Qwen3-VL conditioner")))
        del hidden, visual, deepstack, image, ids, graph

    vae.build_plans(
        root / "vae", vae_config, writer, height=height, width=width, verbose=request.verbose
    )
    with writer.open_section("denoiser.plan") as output:
        dit.build_plan(
            root / "transformer",
            dit_config,
            output,
            latent_height=height // scale,
            latent_width=width // scale,
            text_tokens=text_tokens,
            verbose=request.verbose,
            fp8_scales=fp8_scales,
        )

    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "height": height,
            "width": width,
            "scale": scale,
            "channels": vae_config.z_dim,
            "text_hidden_size": text_config.hidden,
            "latents_mean": vae_config.latents_mean,
            "latents_std": vae_config.latents_std,
            "train_steps": train_steps,
            "shift": shift,
            **prompt,
        },
    )
