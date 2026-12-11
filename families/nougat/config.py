# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the model, image processor and byte-level decode vocabulary."""

import json
from dataclasses import dataclass
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata

from .support import _matches, describe


@dataclass(frozen=True)
class Encoder:
    height: int = 896
    width: int = 672
    patch_size: int = 4
    depths: tuple[int, ...] = (2, 2, 14, 2)
    heads: tuple[int, ...] = (4, 8, 16, 32)
    window: int = 7
    width_first: int = 128
    eps: float = 1e-5

    @property
    def sequence_length(self) -> int:
        factor = self.patch_size * 2 ** (len(self.depths) - 1)
        return (self.height // factor) * (self.width // factor)


@dataclass(frozen=True)
class Decoder:
    num_layers: int = 10
    num_heads: int = 16
    hidden_size: int = 1024
    intermediate_size: int = 4096
    max_positions: int = 4096
    vocab_size: int = 50_000
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass(frozen=True)
class NougatConfig:
    encoder: Encoder
    decoder: Decoder
    vocab: tuple[str, ...]
    special_ids: tuple[int, ...]


_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"nougat duplicate JSON member {key!r}")
        obj[key] = value
    return obj


def _read_object(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(obj, dict):
        raise ValueError(f"nougat expected an object in {path.name}")
    return obj


def decode_vocabulary(raw: dict, *, size: int) -> tuple[tuple[str, ...], tuple[int, ...]]:
    model = raw.get("model")
    added = raw.get("added_tokens")
    if (
        not _matches(raw.get("decoder"), {"type": "ByteLevel"})
        or not _matches(model, {"type": "BPE"})
        or not isinstance(model.get("vocab"), dict)
        or not isinstance(added, list)
    ):
        raise ValueError("nougat requires a byte-level BPE tokenizer with explicit added tokens")
    tokens = [""] * size
    for token, index in model["vocab"].items():
        if not token or type(index) is not int or not 0 <= index < size or tokens[index]:
            raise ValueError(f"nougat invalid vocabulary id for {token!r}")
        tokens[index] = token
    if not all(tokens):
        raise ValueError("nougat vocabulary does not cover every decoder id")
    seen = set()
    special = []
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("nougat invalid added token")
        index = entry.get("id")
        if (
            type(index) is not int
            or not 0 <= index < size
            or index in seen
            or tokens[index] != entry.get("content")
            or type(entry.get("special")) is not bool
        ):
            raise ValueError("nougat invalid added token")
        seen.add(index)
        if entry["special"]:
            special.append(index)
    return tuple(tokens), tuple(sorted(special))


def resolve(model_dir: Path) -> NougatConfig:
    root = _read_object(model_dir / "config.json")
    if describe(ModelMetadata(root, {})) is None:
        raise ValueError("nougat expects a Nougat-base checkpoint")
    encoder, decoder = Encoder(), Decoder()
    if not _matches(
        {
            "layer_norm_eps": 1e-5,
            "mlp_ratio": 4.0,
            "hidden_act": "gelu",
            "qkv_bias": True,
            "use_absolute_embeddings": False,
            **root["encoder"],
        },
        {
            "hidden_size": decoder.hidden_size,
            "num_channels": 3,
            "num_heads": list(encoder.heads),
            "patch_size": encoder.patch_size,
            "window_size": encoder.window,
            "layer_norm_eps": encoder.eps,
            "mlp_ratio": 4.0,
            "hidden_act": "gelu",
            "qkv_bias": True,
            "use_absolute_embeddings": False,
        },
    ):
        raise ValueError("nougat does not support this Donut-Swin configuration")
    if not _matches(
        root["decoder"],
        {
            "decoder_attention_heads": decoder.num_heads,
            "decoder_ffn_dim": decoder.intermediate_size,
            "max_position_embeddings": decoder.max_positions,
            "is_decoder": True,
            "add_cross_attention": True,
            "add_final_layer_norm": True,
            "cross_attention_hidden_size": None,
            "scale_embedding": True,
            "tie_word_embeddings": False,
            "activation_function": "gelu",
            "bos_token_id": 0,
            "pad_token_id": 1,
            "eos_token_id": 2,
        },
    ):
        raise ValueError("nougat does not support this mBART decoder configuration")

    generation = _read_object(model_dir / "generation_config.json")
    control_ids = {
        "bos_token_id": 0,
        "eos_token_id": 2,
        "forced_eos_token_id": 2,
        "pad_token_id": 1,
    }
    if not _matches(generation, control_ids):
        raise ValueError("nougat generation requires BOS 0, EOS 2 and padding 1")
    greedy_defaults = {
        "do_sample": False,
        "num_beams": 1,
        "min_length": 0,
        "no_repeat_ngram_size": 0,
        "repetition_penalty": 1.0,
        "decoder_start_token_id": None,
        "bad_words_ids": None,
    }
    unknown = (
        generation.keys()
        - control_ids.keys()
        - greedy_defaults.keys()
        - {
            "_from_model_config",
            "transformers_version",
        }
    )
    controls = {key: value for key, value in generation.items() if key in greedy_defaults}
    if unknown or not _matches(greedy_defaults, controls):
        raise ValueError("nougat checkpoint contains unsupported generation settings")

    preprocess_defaults = {
        "do_crop_margin": True,
        "do_resize": True,
        "do_thumbnail": True,
        "do_align_long_axis": False,
        "do_pad": True,
        "do_rescale": True,
        "do_normalize": True,
        "image_mean": list(_MEAN),
        "image_std": list(_STD),
        "resample": 2,
        "rescale_factor": 1.0 / 255.0,
        "size": {"height": encoder.height, "width": encoder.width},
    }
    if not _matches(
        {**preprocess_defaults, **_read_object(model_dir / "preprocessor_config.json")},
        {**preprocess_defaults, "image_processor_type": "NougatImageProcessor"},
    ):
        raise ValueError("nougat does not support this image processor configuration")

    if not _matches(
        _read_object(model_dir / "tokenizer_config.json"),
        {
            "tokenizer_class": "NougatTokenizer",
            "clean_up_tokenization_spaces": False,
        },
    ):
        raise ValueError("nougat expects its byte-level tokenizer")
    vocab, special_ids = decode_vocabulary(
        _read_object(model_dir / "tokenizer.json"), size=decoder.vocab_size
    )
    if vocab[:4] != ("<s>", "<pad>", "</s>", "<unk>") or not set(range(4)) <= set(special_ids):
        raise ValueError("nougat tokenizer does not match the configured control ids")
    return NougatConfig(encoder, decoder, vocab, special_ids)
