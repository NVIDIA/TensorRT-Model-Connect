# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native HunyuanImage 2.1 text-to-image bundle."""

import json
from pathlib import Path

from .weights import read_json, validate_byt5_config, validate_vae_config

_GLYPH_TOKENS = 128
_PREFIX_TOKENS = 34


def _merges(source) -> list[list[str]]:
    merges = []
    for i, line in enumerate(source):
        if i == 0 and line.startswith("#version:"):
            continue
        entry = line.strip()
        if not entry:
            continue
        parts = entry.split(" ")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"invalid Qwen merge at line {i + 1}")
        merges.append(parts)
    return merges


def _special_tokens(config: dict) -> list[dict]:
    tokens = []
    for key, value in config["added_tokens_decoder"].items():
        if not key.isascii() or not key.isdecimal() or key != str(int(key)):
            raise ValueError("expected canonical decimal ids in the HunyuanImage tokenizer")
        tokens.append({**value, "id": int(key)})
    return tokens


def _real(value):
    return type(value) in (float, int) and abs(value) <= 3.402823466e38


def _tokenizer(path: Path, text_vocab: int, glyph_vocab: int) -> bytes:
    text = read_json(path / "tokenizer/tokenizer_config.json")
    glyph = read_json(path / "tokenizer_2/tokenizer_config.json")
    if (
        text["tokenizer_class"] != "Qwen2Tokenizer"
        or text["add_bos_token"]
        or text["add_prefix_space"]
        or glyph["tokenizer_class"] != "ByT5Tokenizer"
        or glyph["eos_token"] != "</s>"
        or glyph["pad_token"] != "<pad>"
    ):
        raise ValueError("unsupported HunyuanImage tokenizer configuration")
    vocab = read_json(path / "tokenizer/vocab.json")

    text_special = _special_tokens(text)
    with (path / "tokenizer/merges.txt").open(encoding="utf-8") as source:
        merges = _merges(source)
    glyph_special = _special_tokens(glyph)
    _validate_tokenizer(vocab, merges, text_special, glyph_special, text_vocab, glyph_vocab)
    return json.dumps(
        {
            "vocab": vocab,
            "merges": merges,
            "text_pad": next(t["id"] for t in text_special if t["content"] == text["pad_token"]),
            "text_special": text_special,
            "glyph_special": glyph_special,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def _validate_tokenizer(vocab, merges, text_special, glyph_special, text_vocab, glyph_vocab):
    if len(vocab) > text_vocab or glyph_vocab <= 258:
        raise ValueError("HunyuanImage tokenizer exceeds its embedding table")
    if any(type(i) is not int for i in vocab.values()) or set(vocab.values()) != set(
        range(len(vocab))
    ):
        raise ValueError("HunyuanImage byte vocabulary must have unique contiguous ids")

    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    encoded = {chr(i) for i in direct} | {chr(256 + i) for i in range(256 - len(direct))}
    if not encoded.issubset(vocab):
        raise ValueError("HunyuanImage byte vocabulary is incomplete")
    if len({tuple(m) for m in merges}) != len(merges):
        raise ValueError("HunyuanImage tokenizer contains duplicate merges")
    if any(a not in vocab or b not in vocab or a + b not in vocab for a, b in merges):
        raise ValueError("HunyuanImage tokenizer contains an out-of-vocabulary merge")
    if any(t["id"] >= text_vocab for t in text_special) or any(
        t["id"] >= glyph_vocab for t in glyph_special
    ):
        raise ValueError("HunyuanImage added token exceeds its embedding table")


def _guidance(root: Path, part: str) -> dict:
    config = read_json(root / part / "guider_config.json")
    if (
        config["_class_name"] != "AdaptiveProjectedMixGuidance"
        or not config["enabled"]
        or config["use_original_formulation"]
        or config["guidance_rescale"] != 0
        or config["start"] != 0
        or config["stop"] != 1
    ):
        raise ValueError(f"unsupported HunyuanImage guidance configuration in {part}")
    values = {
        "scale": config["guidance_scale"],
        "projected_scale": config["adaptive_projected_guidance_scale"],
        "momentum": config["adaptive_projected_guidance_momentum"],
        "norm_threshold": config["adaptive_projected_guidance_rescale"],
        "eta": config["eta"],
        "projected_start_step": config["adaptive_projected_guidance_start_step"],
    }
    start = values["projected_start_step"]
    rates = ("scale", "projected_scale", "norm_threshold")
    if (
        not all(_real(v) for key, v in values.items() if key != "projected_start_step")
        or any(values[key] < 0 for key in rates)
        or abs(values["momentum"]) > 1
        or type(start) is not int
        or not 0 <= start <= 2**31 - 1
    ):
        raise ValueError(f"invalid HunyuanImage guidance values in {part}")
    return values


def _geometry(height, width, tokens, factor: int) -> tuple[int, int, int]:
    height = 2048 if height is None else height
    width = 2048 if width is None else width
    tokens = 1000 if tokens is None else tokens
    if any(type(value) is not int for value in (height, width, tokens)):
        raise ValueError("HunyuanImage image dimensions and sequence length must be integers")
    if (
        min(height, width) < 2 * factor
        or height % (2 * factor)
        or width % (2 * factor)
        or (height // factor) * (width // factor) > 4096
        or max(height, width) > 4096
    ):
        raise ValueError(
            "HunyuanImage image sides must be multiples of 64 with at most 4096 latent tokens"
        )
    if not 2 <= tokens <= 1000:
        raise ValueError("HunyuanImage max_sequence_length must be within 2..1000")
    return height, width, tokens


def _scheduler(root: Path) -> dict:
    scheduler = read_json(root / "scheduler/scheduler_config.json")
    if (
        scheduler["_class_name"] != "FlowMatchEulerDiscreteScheduler"
        or scheduler["shift_terminal"] is not None
        or any(
            scheduler[k]
            for k in (
                "invert_sigmas",
                "stochastic_sampling",
                "use_beta_sigmas",
                "use_dynamic_shifting",
                "use_exponential_sigmas",
                "use_karras_sigmas",
            )
        )
        or not _real(scheduler["shift"])
        or scheduler["shift"] <= 0
        or type(scheduler["num_train_timesteps"]) is not int
        or not 0 < scheduler["num_train_timesteps"] <= 2**31 - 1
    ):
        raise ValueError("unsupported HunyuanImage flow-match schedule")
    return {"shift": scheduler["shift"], "train_timesteps": scheduler["num_train_timesteps"]}


def build(request, writer) -> None:
    """Build the four engines and publish the family bundle."""
    if (request.task, request.backend, request.precision) != ("text_to_image", "trt", "bf16"):
        raise ValueError("HunyuanImage requires text_to_image, trt and bf16")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("HunyuanImage builds one image on one GPU")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.fp32_layers
        or request.quantization not in (None, "none")
    ):
        raise ValueError("unsupported HunyuanImage build option")

    if request.dynamic_kv_cache:
        raise NotImplementedError("hunyuan_image does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("hunyuan_image does not support max_prefill_tokens")

    root = Path(request.model_dir)
    model = read_json(root / "model_index.json")
    if model["_class_name"] != "HunyuanImagePipeline":
        raise ValueError("expected a HunyuanImagePipeline checkpoint")
    vae = read_json(root / "vae/config.json")
    validate_vae_config(vae)
    transformer = read_json(root / "transformer/config.json")
    factor = vae["spatial_compression_ratio"]
    if (
        factor != 32
        or vae["out_channels"] != 3
        or vae["latent_channels"] != 64
        or transformer["in_channels"] != 64
        or transformer["text_embed_dim"] != 3584
        or transformer["text_embed_2_dim"] != 1472
        or any(
            type(transformer[key]) is not int
            for key in ("in_channels", "text_embed_dim", "text_embed_2_dim")
        )
    ):
        raise ValueError("HunyuanImage VAE geometry conflicts with the denoiser")
    height, width, text_tokens = _geometry(
        request.image_height, request.image_width, request.max_sequence_length, factor
    )
    text_vocab = read_json(root / "text_encoder/config.json")["text_config"]["vocab_size"]
    glyph_config = read_json(root / "text_encoder_2/config.json")
    validate_byt5_config(glyph_config)
    glyph_vocab = glyph_config["vocab_size"]
    tokenizer = _tokenizer(root, text_vocab, glyph_vocab)
    scheduler = _scheduler(root)
    guider = _guidance(root, "guider")
    ocr_guider = _guidance(root, "ocr_guider")

    from .byt5 import build_byt5
    from .denoiser import build_denoiser
    from .qwen import build_text_encoder_plan, load_text_encoder
    from .vae import build_vae

    writer.set_header(family="hunyuan_image", task=request.task, backend=request.backend)
    text_config, text_weights = load_text_encoder(root / "text_encoder")
    if text_config.hidden != transformer["text_embed_dim"]:
        raise ValueError("HunyuanImage text width conflicts with the denoiser")
    with writer.open_section("text.plan") as section:
        build_text_encoder_plan(
            text_config,
            text_weights,
            section,
            prefix_tokens=_PREFIX_TOKENS,
            text_tokens=text_tokens,
            verbose=request.verbose,
        )
    del text_weights
    with writer.open_section("glyph.plan") as section:
        glyph_width = build_byt5(root / "text_encoder_2", section, _GLYPH_TOKENS, request.verbose)
    if glyph_width != transformer["text_embed_2_dim"]:
        raise ValueError("HunyuanImage glyph width conflicts with the denoiser")
    latent_h, latent_w = height // factor, width // factor
    with writer.open_section("denoiser.plan") as section:
        build_denoiser(
            root / "transformer",
            section,
            height=latent_h,
            width=latent_w,
            text_tokens=text_tokens,
            glyph_tokens=_GLYPH_TOKENS,
            verbose=request.verbose,
        )
    with writer.open_section("vae.plan") as section:
        build_vae(root / "vae", section, height=latent_h, width=latent_w, verbose=request.verbose)

    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "height": height,
            "width": width,
            "factor": factor,
            "latent_channels": vae["latent_channels"],
            "text_tokens": text_tokens,
            "text_width": text_config.hidden,
            "text_vocab": text_config.vocab_size,
            "glyph_width": glyph_width,
            "glyph_vocab": glyph_vocab,
            "scheduler": scheduler,
            "guider": guider,
            "ocr_guider": ocr_guider,
        },
    )
