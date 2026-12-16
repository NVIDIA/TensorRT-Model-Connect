# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native HunyuanVideo 1.5 text-to-video bundle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .weights import (
    read_json,
    validate_byt5_config,
    validate_text_encoder_config,
    validate_transformer_config,
    validate_vae_config,
)

_GLYPH_TOKENS = 256
_PREFIX_TOKENS = 108
_DEFAULT_HEIGHT = 480
_DEFAULT_WIDTH = 848
_DEFAULT_FRAMES = 121
_DEFAULT_TOKENS = 1000
_MAX_LATENT_TOKENS = 65536
_CHAT_TEMPLATE_MARKERS = (
    "<|im_start|>{{ message['role'] }}",
    "{{ message['content'] }}<|im_end|>",
    "{% if add_generation_prompt %}<|im_start|>assistant",
)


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


def _special_tokens(config: dict, *, allow_normalized: bool = False) -> list[dict]:
    decoder = config.get("added_tokens_decoder")
    if not isinstance(decoder, dict):
        raise ValueError("HunyuanVideo 1.5 tokenizer is missing added_tokens_decoder")
    tokens = []
    for key, value in decoder.items():
        if not key.isascii() or not key.isdecimal() or key != str(int(key)):
            raise ValueError("expected canonical decimal ids in the HunyuanVideo 1.5 tokenizer")
        if not isinstance(value, dict) or not isinstance(value.get("content"), str):
            raise ValueError("invalid added token entry in the HunyuanVideo 1.5 tokenizer")
        if type(value.get("lstrip")) is not bool or type(value.get("rstrip")) is not bool:
            raise ValueError("added token lstrip/rstrip must be booleans")
        single_word = value.get("single_word", False)
        normalized = value.get("normalized", False)
        if type(single_word) is not bool or single_word:
            raise ValueError("HunyuanVideo 1.5 tokenizer does not support single_word added tokens")
        if type(normalized) is not bool or (not allow_normalized and normalized):
            raise ValueError(
                "HunyuanVideo 1.5 Qwen tokenizer does not support normalized added tokens"
            )
        tokens.append(
            {**value, "single_word": single_word, "normalized": normalized, "id": int(key)}
        )
    return tokens


def _real(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and abs(value) <= 3.402823466e38


def _validate_chat_template(path: Path) -> None:
    chat_template = path / "tokenizer/chat_template.jinja"
    if not chat_template.is_file():
        raise FileNotFoundError(f"HunyuanVideo 1.5 checkpoint is missing {chat_template}")
    content = chat_template.read_text(encoding="utf-8")
    if not all(marker in content for marker in _CHAT_TEMPLATE_MARKERS):
        raise ValueError("unsupported HunyuanVideo 1.5 chat_template.jinja framing")


def _tokenizer(path: Path, text_vocab: int, glyph_vocab: int) -> bytes:
    text = read_json(path / "tokenizer/tokenizer_config.json")
    glyph = read_json(path / "tokenizer_2/tokenizer_config.json")
    if (
        text.get("tokenizer_class") != "Qwen2Tokenizer"
        or text.get("add_bos_token") is not False
        or text.get("add_prefix_space") is not False
        or text.get("padding_side", "right") != "right"
        or text.get("truncation_side", "right") != "right"
        or glyph.get("tokenizer_class") != "ByT5Tokenizer"
        or glyph.get("eos_token") != "</s>"
        or glyph.get("pad_token") != "<pad>"
        or glyph.get("padding_side", "right") != "right"
        or glyph.get("truncation_side", "right") != "right"
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 tokenizer configuration")
    _validate_chat_template(path)
    vocab = read_json(path / "tokenizer/vocab.json")

    text_special = _special_tokens(text, allow_normalized=False)
    with (path / "tokenizer/merges.txt").open(encoding="utf-8") as source:
        merges = _merges(source)
    glyph_special = _special_tokens(glyph, allow_normalized=True)
    _validate_tokenizer(vocab, merges, text_special, glyph_special, text_vocab, glyph_vocab)
    pad_matches = [t["id"] for t in text_special if t["content"] == text.get("pad_token")]
    if len(pad_matches) != 1:
        raise ValueError("HunyuanVideo 1.5 tokenizer pad_token must map to one added token id")
    return json.dumps(
        {
            "vocab": vocab,
            "merges": merges,
            "text_pad": pad_matches[0],
            "text_special": text_special,
            "glyph_special": glyph_special,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def _validate_tokenizer(vocab, merges, text_special, glyph_special, text_vocab, glyph_vocab):
    if len(vocab) > text_vocab or glyph_vocab <= 258:
        raise ValueError("HunyuanVideo 1.5 tokenizer exceeds its embedding table")
    if any(type(i) is not int for i in vocab.values()) or set(vocab.values()) != set(
        range(len(vocab))
    ):
        raise ValueError("HunyuanVideo 1.5 byte vocabulary must have unique contiguous ids")

    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    encoded = {chr(i) for i in direct} | {chr(256 + i) for i in range(256 - len(direct))}
    if not encoded.issubset(vocab):
        raise ValueError("HunyuanVideo 1.5 byte vocabulary is incomplete")
    if len({tuple(m) for m in merges}) != len(merges):
        raise ValueError("HunyuanVideo 1.5 tokenizer contains duplicate merges")
    if any(a not in vocab or b not in vocab or a + b not in vocab for a, b in merges):
        raise ValueError("HunyuanVideo 1.5 tokenizer contains an out-of-vocabulary merge")
    if any(t["id"] < 0 or t["id"] >= text_vocab or not t["content"] for t in text_special) or any(
        t["id"] < 0 or t["id"] >= glyph_vocab or not t["content"] for t in glyph_special
    ):
        raise ValueError("HunyuanVideo 1.5 added token exceeds its embedding table")
    if len({t["content"] for t in text_special}) != len(text_special) or len(
        {t["content"] for t in glyph_special}
    ) != len(glyph_special):
        raise ValueError("HunyuanVideo 1.5 tokenizer contains duplicate added token literals")
    id_to_token = {i: tok for tok, i in vocab.items()}
    for t in text_special:
        if t["id"] in id_to_token and id_to_token[t["id"]] != t["content"]:
            raise ValueError("HunyuanVideo 1.5 added token id collides with base vocabulary")


def _guidance(root: Path) -> dict:
    config = read_json(root / "guider/guider_config.json")
    if (
        config.get("_class_name") != "ClassifierFreeGuidance"
        or config.get("enabled") is not True
        or config.get("use_original_formulation") is not False
        or config.get("guidance_rescale") != 0
        or config.get("start") != 0
        or config.get("stop") != 1
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 guidance configuration")
    scale = config.get("guidance_scale")
    if not _real(scale) or scale < 0:
        raise ValueError("invalid HunyuanVideo 1.5 guidance_scale")
    return {"scale": float(scale)}


def _scheduler(root: Path) -> dict:
    scheduler = read_json(root / "scheduler/scheduler_config.json")
    shift = scheduler.get("shift")
    if (
        scheduler.get("_class_name") != "FlowMatchEulerDiscreteScheduler"
        or scheduler.get("shift_terminal") is not None
        or any(
            scheduler.get(k) is not False
            for k in (
                "invert_sigmas",
                "stochastic_sampling",
                "use_beta_sigmas",
                "use_dynamic_shifting",
                "use_exponential_sigmas",
                "use_karras_sigmas",
            )
        )
        or not _real(shift)
        or shift <= 0
        or np.float32(shift) <= 0
        or not np.isfinite(np.float32(shift))
        or type(scheduler.get("num_train_timesteps")) is not int
        or not 0 < scheduler["num_train_timesteps"] <= 2**31 - 1
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 flow-match schedule")
    shift_f32 = float(np.float32(shift))
    prev = np.float32(1.0)
    for i in range(1, 1000):
        sigma = (1000 - i) / 1000.0
        cur = np.float32((shift_f32 * sigma) / ((1.0 - sigma) + shift_f32 * sigma))
        if not (prev > cur > np.float32(0.0)):
            raise ValueError("HunyuanVideo 1.5 scheduler shift collapses adjacent FP32 sigmas")
        prev = cur
    return {
        "shift": shift_f32,
        "train_timesteps": int(scheduler["num_train_timesteps"]),
    }


def _geometry(
    height, width, num_frames, tokens, spatial_factor: int, temporal_factor: int
) -> tuple[int, int, int, int]:
    height = _DEFAULT_HEIGHT if height is None else height
    width = _DEFAULT_WIDTH if width is None else width
    num_frames = _DEFAULT_FRAMES if num_frames is None else num_frames
    tokens = _DEFAULT_TOKENS if tokens is None else tokens
    if any(type(value) is not int for value in (height, width, num_frames, tokens)):
        raise ValueError(
            "HunyuanVideo 1.5 dimensions, frames, and sequence length must be integers"
        )
    if (
        min(height, width) < spatial_factor
        or height % spatial_factor
        or width % spatial_factor
        or max(height, width) > 4096
    ):
        raise ValueError("HunyuanVideo 1.5 height and width must be multiples of 16 up to 4096")
    if num_frames < 1 or num_frames > 257 or (num_frames - 1) % temporal_factor:
        raise ValueError("HunyuanVideo 1.5 video_num_frames must satisfy 4k + 1 within 1..257")
    latent_frames = (num_frames - 1) // temporal_factor + 1
    latent_hw = (height // spatial_factor) * (width // spatial_factor)
    if latent_hw > 4096:
        raise ValueError("HunyuanVideo 1.5 per-frame latent spatial area exceeds 4096 tokens")
    latent_tokens = latent_frames * latent_hw
    if latent_tokens > _MAX_LATENT_TOKENS:
        raise ValueError("HunyuanVideo 1.5 latent token count exceeds 65536")
    if not 2 <= tokens <= 1000:
        raise ValueError("HunyuanVideo 1.5 max_sequence_length must be within 2..1000")
    return height, width, num_frames, tokens


def build(request, writer) -> None:
    """Build the four TensorRT engines and publish the HunyuanVideo 1.5 bundle."""
    if (request.task, request.backend, request.precision) != ("text_to_video", "trt", "bf16"):
        raise ValueError("HunyuanVideo 1.5 requires text_to_video, trt, and bf16")
    if (request.tensor_parallel_size, request.context_parallel_size, request.max_batch_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("HunyuanVideo 1.5 builds one video on one GPU")
    if (
        request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.fp32_layers
        or request.quantization not in (None, "none")
    ):
        raise ValueError("unsupported HunyuanVideo 1.5 build option")
    if request.dynamic_kv_cache:
        raise NotImplementedError("hunyuan_video1_5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("hunyuan_video1_5 does not support max_prefill_tokens")

    root = Path(request.model_dir)
    model = read_json(root / "model_index.json")
    if model.get("_class_name") != "HunyuanVideo15Pipeline":
        raise ValueError("expected a HunyuanVideo15Pipeline checkpoint")

    vae = read_json(root / "vae/config.json")
    if vae.get("_class_name") != "AutoencoderKLHunyuanVideo15":
        raise ValueError("expected an AutoencoderKLHunyuanVideo15 VAE checkpoint")
    validate_vae_config(vae)

    transformer = read_json(root / "transformer/config.json")
    validate_transformer_config(transformer)

    spatial_factor = vae["spatial_compression_ratio"]
    temporal_factor = vae["temporal_compression_ratio"]
    if (
        spatial_factor != 16
        or temporal_factor != 4
        or vae["out_channels"] != 3
        or vae["latent_channels"] != 32
        or transformer["out_channels"] != vae["latent_channels"]
        or transformer["text_embed_dim"] != 3584
        or transformer["text_embed_2_dim"] != 1472
    ):
        raise ValueError("HunyuanVideo 1.5 VAE geometry conflicts with the denoiser")

    height, width, num_frames, text_tokens = _geometry(
        request.image_height,
        request.image_width,
        request.video_num_frames,
        request.max_sequence_length,
        spatial_factor,
        temporal_factor,
    )

    text_cfg_preview = validate_text_encoder_config(read_json(root / "text_encoder/config.json"))
    if text_cfg_preview.hidden != transformer["text_embed_dim"]:
        raise ValueError("HunyuanVideo 1.5 text width conflicts with the denoiser")

    glyph_config = read_json(root / "text_encoder_2/config.json")
    validate_byt5_config(glyph_config)
    if glyph_config["d_model"] != transformer["text_embed_2_dim"]:
        raise ValueError("HunyuanVideo 1.5 glyph width conflicts with the denoiser")
    glyph_vocab = glyph_config["vocab_size"]

    tokenizer = _tokenizer(root, text_cfg_preview.vocab_size, glyph_vocab)
    scheduler = _scheduler(root)
    guider = _guidance(root)

    from .byt5 import build_byt5
    from .denoiser import build_denoiser
    from .qwen import build_text_encoder_plan, load_text_encoder
    from .vae import build_vae

    writer.set_header(family="hunyuan_video1_5", task=request.task, backend=request.backend)
    text_config, text_weights = load_text_encoder(root / "text_encoder")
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

    latent_frames = (num_frames - 1) // temporal_factor + 1
    latent_h = height // spatial_factor
    latent_w = width // spatial_factor
    with writer.open_section("denoiser.plan") as section:
        build_denoiser(
            root / "transformer",
            section,
            frames=latent_frames,
            height=latent_h,
            width=latent_w,
            text_tokens=text_tokens,
            glyph_tokens=_GLYPH_TOKENS,
            verbose=request.verbose,
        )

    with writer.open_section("vae.plan") as section:
        build_vae(
            root / "vae",
            section,
            frames=latent_frames,
            height=latent_h,
            width=latent_w,
            verbose=request.verbose,
        )

    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "spatial_factor": spatial_factor,
            "temporal_factor": temporal_factor,
            "latent_channels": vae["latent_channels"],
            "text_tokens": text_tokens,
            "text_width": text_config.hidden,
            "text_vocab": text_config.vocab_size,
            "glyph_tokens": _GLYPH_TOKENS,
            "glyph_width": glyph_width,
            "glyph_vocab": glyph_vocab,
            "scheduler": scheduler,
            "guider": guider,
        },
    )
