# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a pure-TensorRT Irodori-TTS v5 Small bundle."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .config import (
    IrodoriModelConfig,
    ModernBertBackboneConfig,
    _loads_json_object,
    load_checkpoint_configs,
)
from .weights import (
    CheckpointReader,
    load_dacvae_decoder_weights,
    resolve_dacvae_weights_path,
)

_MIN_TEXT_LEN = 16
_DEFAULT_MAX_TEXT_LEN = 256
_MAX_CFG_BATCH = 5
_MAX_TOKENIZER_JSON_BYTES = 64 * 1024 * 1024
_BYTE_TOKEN_RE = re.compile(r"<0x([0-9A-F]{2})>")


def _load_tokenizer_json(
    model_dir: Path,
    model_cfg: IrodoriModelConfig,
    backbone_cfg: ModernBertBackboneConfig,
) -> tuple[bytes, int]:
    """Validate and return raw ``tokenizer.json`` bytes alongside its ``unk_id``."""
    path = model_dir / "tokenizer" / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"Irodori-TTS tokenizer.json not found: {path}")
    with path.open("rb") as f:
        raw = f.read(_MAX_TOKENIZER_JSON_BYTES + 1)
    if len(raw) > _MAX_TOKENIZER_JSON_BYTES:
        raise ValueError(
            f"Irodori-TTS tokenizer.json exceeds {_MAX_TOKENIZER_JSON_BYTES} byte limit"
        )
    if b"\x00" in raw:
        raise ValueError("Irodori-TTS tokenizer.json contains an embedded NUL byte")
    parsed = _loads_json_object(raw.decode("utf-8"), "tokenizer.json")
    if "version" in parsed and (type(parsed["version"]) is not str or parsed["version"] != "1.0"):
        raise ValueError(
            f"Irodori-TTS tokenizer.json only supports version '1.0', got {parsed['version']!r}"
        )
    for unsupported_key in ("normalizer", "padding", "truncation"):
        if parsed.get(unsupported_key) is not None:
            raise ValueError(
                f"Irodori-TTS tokenizer.json does not support {unsupported_key}="
                f"{parsed[unsupported_key]!r}"
            )

    pre_tok = parsed.get("pre_tokenizer")
    if pre_tok is not None:
        if not isinstance(pre_tok, dict) or pre_tok.get("type") != "Metaspace":
            raise ValueError(
                f"Irodori-TTS tokenizer.json only supports null or Metaspace pre_tokenizer, "
                f"got {pre_tok!r}"
            )
        extra_pre = set(pre_tok) - {"type", "replacement", "prepend_scheme", "split"}
        if extra_pre:
            raise ValueError(
                f"Irodori-TTS tokenizer.json Metaspace has unsupported keys: {sorted(extra_pre)}"
            )
        replacement = pre_tok.get("replacement", "\u2581")
        if type(replacement) is not str or len(replacement) != 1:
            raise ValueError(
                f"Irodori-TTS tokenizer.json Metaspace replacement must be a 1-char string, "
                f"got {replacement!r}"
            )
        prepend_scheme = pre_tok.get("prepend_scheme", "always")
        if prepend_scheme not in ("always", "first", "never"):
            raise ValueError(
                f"Irodori-TTS tokenizer.json unsupported Metaspace prepend_scheme={prepend_scheme!r}"
            )
        split = pre_tok.get("split", True)
        if type(split) is not bool:
            raise ValueError("Irodori-TTS tokenizer.json Metaspace split must be a boolean")

    model = parsed.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram":
        raise ValueError("Irodori-TTS requires a SentencePiece Unigram tokenizer.json")

    vocab = model.get("vocab")
    if not isinstance(vocab, list) or len(vocab) != model_cfg.text_vocab_size:
        raise ValueError(
            f"Irodori-TTS Unigram base vocab size ({len(vocab) if isinstance(vocab, list) else None}) "
            f"does not match checkpoint text_vocab_size ({model_cfg.text_vocab_size})"
        )

    byte_fallback = model.get("byte_fallback", False)
    if type(byte_fallback) is not bool:
        raise ValueError("Irodori-TTS tokenizer.json model.byte_fallback must be a boolean")

    byte_tokens_seen: set[int] = set()
    for idx, entry in enumerate(vocab):
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or type(entry[0]) is not str
            or type(entry[1]) not in (int, float)
            or not np.isfinite(float(entry[1]))
        ):
            raise ValueError(f"Irodori-TTS tokenizer.json invalid vocab entry at index {idx}")
        match = _BYTE_TOKEN_RE.fullmatch(entry[0])
        if match and byte_fallback:
            byte_val = int(match.group(1), 16)
            if byte_val in byte_tokens_seen:
                raise ValueError(f"Duplicate byte fallback token in tokenizer.json: {entry[0]}")
            byte_tokens_seen.add(byte_val)
    if byte_fallback and len(byte_tokens_seen) != 256:
        raise ValueError(
            f"Irodori-TTS tokenizer.json sets byte_fallback=true but defines only "
            f"{len(byte_tokens_seen)}/256 byte tokens"
        )

    added = parsed.get("added_tokens", [])
    if not isinstance(added, list):
        raise ValueError("Irodori-TTS tokenizer.json added_tokens must be a list")

    expected_special = {
        model_cfg.text_vocab_size + idx: token
        for idx, token in enumerate(model_cfg.text_special_tokens)
    }
    added_by_id: dict[int, str] = {}
    seen_contents: set[str] = set()
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("Irodori-TTS tokenizer.json added_tokens entries must be objects")
        tok_id = entry.get("id")
        content = entry.get("content")
        if type(tok_id) is not int or type(content) is not str or not content:
            raise ValueError(f"Invalid added_tokens entry in tokenizer.json: {entry!r}")
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if flag in entry:
                if type(entry[flag]) is not bool or entry[flag]:
                    raise ValueError(
                        f"Irodori-TTS tokenizer.json added_tokens flag {flag!r} must be false"
                    )
        if "special" in entry and type(entry["special"]) is not bool:
            raise ValueError("Irodori-TTS tokenizer.json added_tokens 'special' must be a boolean")
        if tok_id < 0 or tok_id >= model_cfg.vocab_size_resolved:
            raise ValueError(
                f"Irodori-TTS added_token id {tok_id} outside [0, {model_cfg.vocab_size_resolved})"
            )
        if tok_id in added_by_id:
            raise ValueError(f"Duplicate added_token id in tokenizer.json: {tok_id}")
        if content in seen_contents:
            raise ValueError(f"Duplicate added_token content in tokenizer.json: {content!r}")
        if tok_id < model_cfg.text_vocab_size and vocab[tok_id][0] != content:
            raise ValueError(
                f"Irodori-TTS added_token id {tok_id} content {content!r} conflicts with base "
                f"vocabulary piece {vocab[tok_id][0]!r}"
            )
        added_by_id[tok_id] = content
        seen_contents.add(content)

    # Every special token declared by the checkpoint must map to its exact contiguous ID.
    extra_above_base = {
        tid: c for tid, c in added_by_id.items() if tid >= model_cfg.text_vocab_size
    }
    if extra_above_base != expected_special:
        raise ValueError(
            "Irodori-TTS tokenizer.json added_tokens above text_vocab_size do not match "
            "checkpoint text_special_tokens"
        )

    for open_id, close_id in model_cfg.scope_pairs:
        open_tok = model_cfg.text_special_tokens[open_id - model_cfg.text_vocab_size]
        close_tok = model_cfg.text_special_tokens[close_id - model_cfg.text_vocab_size]
        if (
            len(open_tok) < 3
            or not open_tok.startswith("<")
            or not open_tok.endswith(">")
            or close_tok != f"</{open_tok[1:]}"
        ):
            raise ValueError(
                f"Irodori-TTS invalid scope token pair: open={open_tok!r}, close={close_tok!r}"
            )

    unk_id = model.get("unk_id", 0)
    if type(unk_id) is not int or not 0 <= unk_id < model_cfg.text_vocab_size:
        raise ValueError(
            f"Irodori-TTS tokenizer.json unk_id {unk_id!r} outside [0, {model_cfg.text_vocab_size})"
        )
    if not 0 <= backbone_cfg.bos_token_id < model_cfg.vocab_size_resolved:
        raise ValueError("Irodori-TTS bos_token_id outside vocabulary range")
    if not 0 <= backbone_cfg.pad_token_id < model_cfg.vocab_size_resolved:
        raise ValueError("Irodori-TTS pad_token_id outside vocabulary range")
    return raw, unk_id


def _pack_duration_unit_head(reader: CheckpointReader, hidden_dim: int) -> bytes:
    """Pack ``unit_out_norm.weight``, ``unit_out_proj.weight`` and ``unit_out_proj.bias``."""
    dp = "duration_predictor"
    norm_w = reader.get_f32(f"{dp}.unit_out_norm.weight").reshape(hidden_dim)
    proj_w = reader.get_f32(f"{dp}.unit_out_proj.weight").reshape(hidden_dim)
    proj_b = reader.get_f32(f"{dp}.unit_out_proj.bias").reshape(1)
    packed = np.concatenate([norm_w, proj_w, proj_b]).astype("<f4", copy=False)
    return packed.tobytes()


def build(request, writer) -> None:
    """Build a pure-TensorRT bundle for ``text_to_speech``.

    ``precision`` sets the DiT projections (fp16 or fp32); every other engine is FP32.
    """
    if (request.task, request.backend) != ("text_to_speech", "trt"):
        raise ValueError("Irodori-TTS requires task=text_to_speech and backend=trt")
    if request.precision not in ("fp16", "fp32"):
        raise ValueError("Irodori-TTS supports fp16 and fp32 precision")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Irodori-TTS requires batch-one, single-device execution")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("Irodori-TTS does not support quantization or precision overrides")
    if request.dynamic_kv_cache:
        raise NotImplementedError("irodori_tts does not support dynamic_kv_cache")
    if any(
        value is not None
        for value in (
            request.graph_transform,
            request.mtp_seq_len,
            request.image_height,
            request.image_width,
            request.video_num_frames,
        )
    ):
        raise ValueError("Irodori-TTS received an unsupported build option")

    root = Path(request.model_dir)
    model_cfg, backbone_cfg = load_checkpoint_configs(root)

    max_text_len = (
        min(_DEFAULT_MAX_TEXT_LEN, model_cfg.max_text_len)
        if request.max_sequence_length is None
        else request.max_sequence_length
    )
    if type(max_text_len) is not int or not _MIN_TEXT_LEN <= max_text_len <= model_cfg.max_text_len:
        raise ValueError(
            f"Irodori-TTS max_sequence_length must be an integer in "
            f"[{_MIN_TEXT_LEN}, {model_cfg.max_text_len}]"
        )

    max_voice_len = model_cfg.max_voice_len
    max_style_len = model_cfg.max_style_len
    max_caption_len = max(max_voice_len, max_style_len)
    max_latent_frames = model_cfg.max_clip_frames
    # Context KV concatenates [text, voice, style] along the sequence dimension.
    max_ctx_len = max_text_len + max_voice_len + max_style_len
    if (
        max_text_len > 16384
        or max_voice_len > 16384
        or max_style_len > 16384
        or max_ctx_len > 65536
    ):
        raise ValueError("Irodori-TTS sequence or context length exceeds runtime limit")
    if max_latent_frames > 65536:
        raise ValueError(f"Irodori-TTS max_clip_frames ({max_latent_frames}) exceeds 65536 limit")
    if len(model_cfg.scope_pairs) > 64:
        raise ValueError("Irodori-TTS supports at most 64 scope token pairs")
    if (
        model_cfg.latent_dim > 4096
        or model_cfg.model_dim > 65536
        or model_cfg.num_layers > 256
        or model_cfg.num_heads > 512
        or model_cfg.head_dim > 2048
        or model_cfg.text_dim > 65536
        or model_cfg.caption_dim > 65536
        or model_cfg.duration_hidden_dim > 65536
        or model_cfg.vocab_size_resolved > 1048576
    ):
        raise ValueError("Irodori-TTS model geometry exceeds runtime limits")
    source_kv_elems = (
        2
        * model_cfg.num_layers
        * model_cfg.model_dim
        * (2 * max_text_len + max_voice_len + max_style_len)
    )
    packed_kv_elems = 2 * model_cfg.num_layers * _MAX_CFG_BATCH * model_cfg.model_dim * max_ctx_len
    if (source_kv_elems + packed_kv_elems) * 4 > (1 << 30):
        raise ValueError("Irodori-TTS aggregate live KV cache bytes exceed 1 GiB runtime limit")

    tokenizer_bytes, unk_token_id = _load_tokenizer_json(root, model_cfg, backbone_cfg)
    dacvae_path = resolve_dacvae_weights_path(root)
    codec_cfg, dacvae_weights = load_dacvae_decoder_weights(dacvae_path)
    if codec_cfg.codebook_dim != model_cfg.latent_dim:
        raise ValueError(
            f"DACVAE codebook_dim ({codec_cfg.codebook_dim}) does not match "
            f"Irodori-TTS latent_dim ({model_cfg.latent_dim})"
        )
    if codec_cfg.hop_length > 65536:
        raise ValueError(f"DACVAE hop_length ({codec_cfg.hop_length}) exceeds runtime limit")
    if max_latent_frames * codec_cfg.hop_length > (1 << 31) - 1:
        raise ValueError("Irodori-TTS maximum PCM sample count exceeds 32-bit signed limit")

    from .graphs import (
        build_caption_encoder_engine,
        build_context_proj_engine,
        build_dacvae_decoder_engine,
        build_dit_engine,
        build_duration_predictor_engine,
        build_text_encoder_engine,
    )

    with CheckpointReader(root / "model.safetensors") as reader:
        reader.validate_checkpoint_tensors(model_cfg, backbone_cfg)
        bracket_codes = reader.get_i8("duration_predictor.bracket_codes")
        unit_head_bytes = _pack_duration_unit_head(reader, model_cfg.duration_hidden_dim)

        scope_pairs = model_cfg.scope_pairs
        writer.set_header(family="irodori_tts", task=request.task, backend=request.backend)
        writer.add_json(
            "runtime.json",
            {
                "tensor_parallel_size": 1,
                "max_text_len": max_text_len,
                "max_voice_len": max_voice_len,
                "max_style_len": max_style_len,
                "max_caption_len": max_caption_len,
                "max_ctx_len": max_ctx_len,
                "max_latent_frames": max_latent_frames,
                "min_latent_frames": model_cfg.min_frames,
                "max_cfg_batch": _MAX_CFG_BATCH,
                "latent_dim": model_cfg.latent_dim,
                "model_dim": model_cfg.model_dim,
                "num_layers": model_cfg.num_layers,
                "num_heads": model_cfg.num_heads,
                "head_dim": model_cfg.head_dim,
                "text_dim": model_cfg.text_dim,
                "caption_dim": model_cfg.caption_dim,
                "duration_hidden_dim": model_cfg.duration_hidden_dim,
                "norm_eps": model_cfg.norm_eps,
                "sample_rate": codec_cfg.sample_rate,
                "hop_length": codec_cfg.hop_length,
                "vocab_size": model_cfg.vocab_size_resolved,
                "base_vocab_size": model_cfg.text_vocab_size,
                "bos_token_id": backbone_cfg.bos_token_id,
                "pad_token_id": backbone_cfg.pad_token_id,
                "unk_token_id": unk_token_id,
                "text_add_bos": model_cfg.text_add_bos,
                "scope_open_ids": [o for o, _ in scope_pairs],
                "scope_close_ids": [c for _, c in scope_pairs],
            },
        )
        writer.add_bytes("tokenizer.json", tokenizer_bytes)
        writer.add_bytes("bracket_codes.bin", bracket_codes.tobytes())
        writer.add_bytes("duration_unit_head.bin", unit_head_bytes)
        writer.add_bytes(
            "text_encoder.plan",
            build_text_encoder_engine(
                reader,
                model_cfg,
                backbone_cfg,
                max_text_len=max_text_len,
                verbose=request.verbose,
            ),
        )
        writer.add_bytes(
            "caption_encoder.plan",
            build_caption_encoder_engine(
                reader,
                model_cfg,
                backbone_cfg,
                max_caption_len=max_caption_len,
                verbose=request.verbose,
            ),
        )
        writer.add_bytes(
            "duration_predictor.plan",
            build_duration_predictor_engine(
                reader,
                model_cfg,
                max_text_len=max_text_len,
                verbose=request.verbose,
            ),
        )
        writer.add_bytes(
            "context_proj.plan",
            build_context_proj_engine(
                reader,
                model_cfg,
                max_text_len=max_text_len,
                max_voice_len=max_voice_len,
                max_style_len=max_style_len,
                verbose=request.verbose,
            ),
        )
        writer.add_bytes(
            "dit.plan",
            build_dit_engine(
                reader,
                model_cfg,
                max_latent_frames=max_latent_frames,
                max_ctx_len=max_ctx_len,
                max_cfg_batch=_MAX_CFG_BATCH,
                verbose=request.verbose,
                precision=request.precision,
                # FP32 keeps level 1 as before; fp16 tactics at level 1 are up to 1.5x slower.
                opt_level=1 if request.precision == "fp32" else 3,
            ),
        )

    writer.add_bytes(
        "dacvae_decoder.plan",
        build_dacvae_decoder_engine(
            codec_cfg,
            dacvae_weights,
            max_latent_frames=max_latent_frames,
            verbose=request.verbose,
        ),
    )
