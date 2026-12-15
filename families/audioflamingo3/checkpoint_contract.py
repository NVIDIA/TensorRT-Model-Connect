# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checks of what the builder accepts from an Audio Flamingo 3 checkpoint.

The native runtime reimplements the checkpoint's tokenizer pipeline, chat template and audio processor. The builder
refuses a checkpoint whose files declare anything else, instead of shipping a bundle whose prompts or features would
differ from the official processor.
"""

from __future__ import annotations

import json
from pathlib import Path

# runtime/bpe_tokenizer.cpp: NFC, then this Split pattern (every match and every gap between matches is a piece),
# then byte-level BPE with merges.
SPLIT_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                 r"|\s*[\r\n]+|\s+(?!\S)|\s+")

# The chat template runtime/prompt.cpp renders (chat_template.jinja of the checkpoint, byte for byte).
CHAT_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "{% endif %}{% for m in messages if m['content'] is not none %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% set audio = namespace(found=False) %}"
    "{% set text_buf = namespace(v='') %}{% for c in m['content'] %}{% if c.get('type') == 'audio' or 'audio' in c %}"
    "{% set audio.found = True %}{% elif c.get('type') == 'text' or 'text' in c %}"
    "{% set text_buf.v = text_buf.v + c['text'] %}{% endif %}{% endfor %}{% if audio.found %}{{ '<sound>' }}"
    "{% endif %}{{ text_buf.v }}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}"
    "<|im_start|>assistant\n{% endif %}"
)

# WhisperFeatureExtractor settings that runtime/audio_frontend.cpp implements.
FEATURE_EXTRACTOR = {
    "feature_extractor_type": "WhisperFeatureExtractor",
    "feature_size": 128,
    "sampling_rate": 16000,
    "hop_length": 160,
    "n_fft": 400,
    "chunk_length": 30,
    "n_samples": 480000,
    "nb_max_frames": 3000,
    "padding_side": "right",
    "padding_value": 0.0,
    "dither": 0.0,
    "return_attention_mask": True,
}

# The AudioFlamingo3Processor defaults (its __init__) the processor_config.json may restate.
AUDIO_TOKEN = "<sound>"
MAX_AUDIO_SECONDS = 600


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"audioflamingo3: {message}")


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"{path.name} must contain one JSON object")
    return value


def tokenizer_bytes(model_dir: Path, *, vocab_size: int | None = None) -> bytes:
    """Return tokenizer.json after checking that it declares the pipeline the native tokenizer implements."""
    data = (model_dir / "tokenizer.json").read_bytes()
    tokenizer = json.loads(data)
    _require(isinstance(tokenizer, dict), "tokenizer.json must contain one JSON object")
    model = tokenizer.get("model")
    _require(isinstance(model, dict) and isinstance(model.get("vocab"), dict),
             "tokenizer.json must declare a native tokenizer model and vocabulary")
    pre_tokenizer = tokenizer.get("pre_tokenizer")
    decoder = tokenizer.get("decoder")
    _require(isinstance(pre_tokenizer, dict) and isinstance(decoder, dict),
             "tokenizer.json must declare the native tokenizer operators")
    steps = pre_tokenizer.get("pretokenizers")
    _require(isinstance(steps, list) and len(steps) == 2 and all(isinstance(step, dict) for step in steps),
             "tokenizer.json must declare the native tokenizer Split and ByteLevel sequence")
    split, byte_level = steps
    supported = (
        model.get("type") == "BPE" and model.get("byte_fallback", False) is False
        and model.get("ignore_merges", False) is False
        and not model.get("continuing_subword_prefix") and not model.get("end_of_word_suffix")
        and tokenizer.get("normalizer") == {"type": "NFC"}
        and pre_tokenizer.get("type") == "Sequence"
        and split.get("type") == "Split" and split.get("pattern") == {"Regex": SPLIT_PATTERN}
        and split.get("behavior") == "Isolated" and split.get("invert") is False
        and byte_level.get("type") == "ByteLevel" and byte_level.get("use_regex") is False
        and byte_level.get("add_prefix_space") is False
        and decoder.get("type") == "ByteLevel")
    _require(supported, "tokenizer.json must declare the NFC normalizer, the Qwen Split pattern and byte-level BPE, "
                        "the pipeline the native tokenizer implements")
    added = tokenizer.get("added_tokens", [])
    _require(isinstance(added, list) and all(isinstance(token, dict) for token in added),
             "tokenizer.json added_tokens must be a list of objects")
    vocab = model["vocab"]
    added_ids: set[int] = set()
    contents: set[str] = set()
    for token in added:
        content, token_id = token.get("content"), token.get("id")
        _require(isinstance(content, str) and bool(content) and content not in vocab
                 and content not in contents, "tokenizer.json has invalid or duplicate added token content")
        _require(type(token_id) is int and len(vocab) <= token_id < len(vocab) + len(added)
                 and token_id not in added_ids, "tokenizer.json has an invalid or duplicate added token id")
        _require(all(token.get(flag, False) is False for flag in ("lstrip", "rstrip", "single_word", "normalized")),
                 "tokenizer.json has an unsupported added token flag")
        _require(type(token.get("special", False)) is bool, "tokenizer.json has an invalid added token flag")
        contents.add(content)
        added_ids.add(token_id)
    if vocab_size is not None:
        ids = list(vocab.values()) + list(added_ids)
        _require(all(type(i) is int and 0 <= i < vocab_size for i in ids),
                 "tokenizer.json has a token id outside the decoder vocabulary")
    return data


def require_tokenizer_config(model_dir: Path) -> None:
    """The tokenizer adds no BOS/EOS around a prompt, as the native runtime assumes."""
    config = _read_json(model_dir / "tokenizer_config.json")
    _require(config.get("add_bos_token", False) is False and config.get("add_eos_token", False) is False,
             "tokenizer_config.json must not add BOS or EOS tokens")
    _require(config.get("clean_up_tokenization_spaces", False) is False,
             "tokenizer_config.json must not clean up tokenization spaces")
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    post = tokenizer.get("post_processor")
    _require(post is None or (isinstance(post, dict) and post.get("type") == "ByteLevel"),
             "tokenizer.json must not declare a post-processor that adds tokens")


def chat_template(model_dir: Path) -> str:
    """The checkpoint's chat template; only the one runtime/prompt.cpp renders is accepted."""
    path = model_dir / "chat_template.jinja"
    if path.is_file():
        template = path.read_text(encoding="utf-8")
    else:
        processor = _read_json(model_dir / "processor_config.json")
        template = processor.get("chat_template")
        _require(isinstance(template, str), "the checkpoint has no chat template")
    _require(template.strip() == CHAT_TEMPLATE, "the chat template differs from the one the native runtime renders")
    return CHAT_TEMPLATE


def audio_settings(model_dir: Path) -> dict:
    """Validate processor_config.json against the front end the native runtime implements."""
    processor = _read_json(model_dir / "processor_config.json")
    _require(processor.get("processor_class") == "AudioFlamingo3Processor",
             "processor_config.json must declare AudioFlamingo3Processor")
    _require(processor.get("audio_token", AUDIO_TOKEN) == AUDIO_TOKEN, f"the audio token must be {AUDIO_TOKEN}")
    max_audio_len = processor.get("max_audio_len", MAX_AUDIO_SECONDS)
    _require(type(max_audio_len) is int and max_audio_len == MAX_AUDIO_SECONDS,
             f"max_audio_len must be {MAX_AUDIO_SECONDS} seconds")
    extractor = processor.get("feature_extractor")
    _require(isinstance(extractor, dict), "processor_config.json must declare a feature extractor")
    _require("feature_size" in extractor, "processor_config.json must explicitly declare feature_size=128")
    for key, value in FEATURE_EXTRACTOR.items():
        actual = extractor.get(key, value)
        same_type = type(actual) is type(value) or (type(value) is float and type(actual) is int)
        _require(same_type and actual == value,
                 f"feature extractor {key}={extractor.get(key)!r} is not supported (expected {value!r})")
    _require(extractor.get("do_normalize", False) is False, "feature normalization is not supported")
    return {
        "sampling_rate": FEATURE_EXTRACTOR["sampling_rate"],
        "n_fft": FEATURE_EXTRACTOR["n_fft"],
        "hop_length": FEATURE_EXTRACTOR["hop_length"],
        "num_mel_bins": FEATURE_EXTRACTOR["feature_size"],
        "window_samples": FEATURE_EXTRACTOR["n_samples"],
        "window_frames": FEATURE_EXTRACTOR["nb_max_frames"],
        "max_windows": MAX_AUDIO_SECONDS // FEATURE_EXTRACTOR["chunk_length"],
    }


def require_unquantized(config: dict) -> None:
    """Refuse quantized derivatives: same identity, different tensor layout."""
    sections = (config, config.get("text_config") or {}, config.get("audio_config") or {})
    _require(not any("quantization_config" in section for section in sections),
             "quantized checkpoints are not supported; build from the BF16 release")
