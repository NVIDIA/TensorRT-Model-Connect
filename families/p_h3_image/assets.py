# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate checkpoint assets before the native image pipeline is built."""

import json
from pathlib import Path

import numpy as np


# The published Qwen split pattern is supported by the native ICU tokenizer.
_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_BYTE_LEVEL_ALPHABET = frozenset(
    map(chr, [*range(33, 127), *range(161, 173), *range(174, 256), *range(256, 324)])
)


def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def validate_vae_statistics(config):
    for name in ("latents_mean", "latents_std"):
        values = config.get(name)
        if (
            not isinstance(values, list)
            or len(values) != 24
            or any(type(value) not in (int, float) for value in values)
        ):
            raise ValueError(f"P-H3-Image requires 24 finite VAE {name} values")
        try:
            with np.errstate(over="ignore", under="ignore"):
                values = np.asarray(values, dtype=np.float32)
        except OverflowError as error:
            raise ValueError(f"P-H3-Image requires 24 finite VAE {name} values") from error
        if not np.isfinite(values).all():
            raise ValueError(f"P-H3-Image requires 24 finite VAE {name} values")
        if name == "latents_std" and np.any(values <= 0):
            raise ValueError("P-H3-Image VAE standard deviations must be positive in FP32")


def encode_runtime_metadata(config, *, height, width, max_prompt_tokens, sigmas):
    """Encode just the profile and component fields used by the native pipeline."""
    text = config["text_encoder"]["text_config"]
    denoiser = config["transformer"]
    vae = config["vae"]
    vocab_size = text["vocab_size"]
    head_dim = text["head_dim"]
    theta = text["rope_parameters"]["rope_theta"]
    if type(vocab_size) is not int or not 0 < vocab_size < 2**31:
        raise ValueError("P-H3-Image requires a positive int32 vocabulary size")
    if type(head_dim) is not int or head_dim != 128:
        raise ValueError("P-H3-Image requires a text head dimension of 128")
    if (
        type(theta) not in (int, float)
        or not 0 < theta <= float(np.finfo(np.float32).max)
        or np.float32(theta) == 0
    ):
        raise ValueError("P-H3-Image requires a positive finite FP32 RoPE theta")
    metadata = dict(
        height=height,
        width=width,
        max_prompt_tokens=max_prompt_tokens,
        text={
            "hidden_size": text["hidden_size"],
            "num_hidden_layers": text["num_hidden_layers"],
            "vocab_size": vocab_size,
            "head_dim": head_dim,
            "rope_parameters": {"rope_theta": theta},
        },
        connector={"hidden_state_indices": config["text_connector"]["hidden_state_indices"]},
        denoiser={key: denoiser[key] for key in ("hidden_size", "time_embed_dim", "num_layers")},
        vae={key: vae[key] for key in ("decoder_num_layers", "latents_mean", "latents_std")},
        sigmas=sigmas,
    )
    return json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _validate_tokenizer(document, vocab_size):
    split, bytelevel = document["pre_tokenizer"]["pretokenizers"]
    if (
        document["normalizer"] != {"type": "NFC"}
        or document["pre_tokenizer"]["type"] != "Sequence"
        or split["type"] != "Split"
        or split["pattern"] != {"Regex": _QWEN_SPLIT}
        or split["behavior"] != "Isolated"
        or split["invert"] is not False
        or bytelevel["type"] != "ByteLevel"
        or bytelevel["use_regex"] is not False
        or bytelevel["add_prefix_space"] is not False
        or document["decoder"]["type"] != "ByteLevel"
    ):
        raise ValueError("expected the P-H3-Image NFC, Qwen Split and ByteLevel tokenizer")

    model = document["model"]
    if (
        model["type"] != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or any(model.get(key) not in (None, "") for key in (
            "continuing_subword_prefix", "end_of_word_suffix"
        ))
        or any(model.get(key, False) for key in ("fuse_unk", "byte_fallback", "ignore_merges"))
    ):
        raise ValueError("expected a deterministic ByteLevel BPE model")
    vocab = model["vocab"]
    if (
        not isinstance(vocab, dict)
        or not 0 < len(vocab) <= vocab_size
        or any(not piece or type(index) is not int for piece, index in vocab.items())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("invalid or noncontiguous BPE vocabulary")
    if not _BYTE_LEVEL_ALPHABET.issubset(vocab):
        raise ValueError("BPE vocabulary must contain the complete byte alphabet")

    merges = model["merges"]
    if not isinstance(merges, list):
        raise ValueError("BPE merges must be an array")
    for merge in merges:
        pair = merge.split(" ", 1) if isinstance(merge, str) else merge
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(piece, str) or piece not in vocab for piece in pair)
            or "".join(pair) not in vocab
        ):
            raise ValueError("BPE merge refers to a missing piece")

    added_tokens = document.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise ValueError("added_tokens must be an array")
    by_id = {index: piece for piece, index in vocab.items()}
    by_piece = dict(vocab)
    for token in added_tokens:
        index, piece = token["id"], token["content"]
        if (
            type(index) is not int
            or not 0 <= index < vocab_size
            or not isinstance(piece, str)
            or not piece
            or by_id.get(index, piece) != piece
            or by_piece.get(piece, index) != index
            or any(token.get(key, False) for key in ("single_word", "rstrip", "normalized"))
            or any(type(token.get(key, False)) is not bool for key in ("special", "lstrip"))
        ):
            raise ValueError("invalid or unsupported added token")
        by_id[index] = piece
        by_piece[piece] = index


def load_tokenizer(path: Path, vocab_size: int) -> bytes:
    raw = path.read_bytes()
    try:
        document = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_json_constant)
        _validate_tokenizer(document, vocab_size)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"P-H3-Image incompatible tokenizer: {error}") from error
    return raw
