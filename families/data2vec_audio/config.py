# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Data2Vec Audio Base CTC inference topology and checkpoint contract."""

from __future__ import annotations

import json
from pathlib import Path

PREFIX = "data2vec_audio."
SAMPLE_RATE = 16000
MIN_SAMPLES = 400
OPT_SAMPLES = 80000
MAX_SAMPLES = 480000
WIDTH = 768
HEADS = 12
FFN_WIDTH = 3072
BLOCKS = 12
CONV_CHANNELS = 512
KERNELS = (10, 3, 3, 3, 3, 2, 2)
STRIDES = (5, 2, 2, 2, 2, 2, 2)
POS_LAYERS = 5
POS_GROUPS = 16
POS_KERNEL = 19
VOCAB_SIZE = 32
EPS = 1e-5

CONFIG = {
    "model_type": "data2vec-audio",
    "architectures": ["Data2VecAudioForCTC"],
    "hidden_size": WIDTH,
    "num_attention_heads": HEADS,
    "intermediate_size": FFN_WIDTH,
    "num_hidden_layers": BLOCKS,
    "conv_dim": [CONV_CHANNELS] * len(KERNELS),
    "conv_kernel": list(KERNELS),
    "conv_stride": list(STRIDES),
    "num_conv_pos_embeddings": POS_LAYERS,
    "num_conv_pos_embedding_groups": POS_GROUPS,
    "conv_pos_kernel_size": POS_KERNEL,
    "vocab_size": VOCAB_SIZE,
    "hidden_act": "gelu",
    "feat_extract_activation": "gelu",
    "layer_norm_eps": EPS,
    "conv_bias": False,
    "add_adapter": False,
    "pad_token_id": 0,
}
# These omitted settings have the same semantics in the pinned reference.
DEFAULTED = {
    "conv_bias",
    "add_adapter",
    "pad_token_id",
    "layer_norm_eps",
    "feat_extract_activation",
    "hidden_act",
    "num_conv_pos_embeddings",
    "num_conv_pos_embedding_groups",
    "conv_pos_kernel_size",
}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle, object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(item, target) for item, target in zip(value, expected)
        )
    return value == expected


def load_config(model_dir: Path) -> list[str]:
    config = read_json(model_dir / "config.json")
    for name, expected in CONFIG.items():
        value = config.get(name, expected if name in DEFAULTED else None)
        if not _matches(value, expected):
            raise ValueError(f"Data2Vec Audio Base requires {name}={expected!r}, got {value!r}")
    preprocessor = read_json(model_dir / "preprocessor_config.json")
    if type(preprocessor.get("sampling_rate")) is not int or preprocessor["sampling_rate"] != SAMPLE_RATE:
        raise ValueError("Data2Vec Audio Base requires a 16000 Hz preprocessor")
    if preprocessor.get("do_normalize", True) is not True:
        raise ValueError("Data2Vec Audio Base requires waveform normalization")
    if not _matches(preprocessor.get("feature_size", 1), 1):
        raise ValueError("Data2Vec Audio Base requires single-channel processor features")

    tokenizer = read_json(model_dir / "tokenizer_config.json")
    special = read_json(model_dir / "special_tokens_map.json")
    if "added_tokens_decoder" in tokenizer or (model_dir / "added_tokens.json").exists():
        raise ValueError("Data2Vec Audio Base does not accept added tokenizer tokens")
    settings = {**tokenizer, **special}
    required = {
        "tokenizer_class": "Wav2Vec2CTCTokenizer",
        "pad_token": "<pad>",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "word_delimiter_token": "|",
        "replace_word_delimiter_char": " ",
        "do_lower_case": False,
        "clean_up_tokenization_spaces": False,
    }
    for name, expected in required.items():
        if not _matches(settings.get(name, expected), expected):
            raise ValueError(f"Data2Vec Audio Base requires tokenizer {name}={expected!r}")

    vocab = read_json(model_dir / "vocab.json")
    if len(vocab) != VOCAB_SIZE or any(type(index) is not int for index in vocab.values()):
        raise ValueError("Data2Vec Audio Base requires 32 integer vocabulary IDs")
    if (
        set(vocab.values()) != set(range(VOCAB_SIZE))
        or vocab.get("<pad>") != 0
        or not {"<s>", "</s>", "<unk>", "|"}.issubset(vocab)
    ):
        raise ValueError("Data2Vec Audio Base vocabulary has invalid CTC IDs")
    if any(not token or not token.isascii() or not token.isprintable() for token in vocab):
        raise ValueError("Data2Vec Audio Base requires printable ASCII vocabulary tokens")
    return sorted(vocab, key=vocab.__getitem__)


def expected_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {}

    def affine(name, outputs, inputs=None):
        shapes[name + ".weight"] = (outputs,) if inputs is None else (outputs, inputs)
        shapes[name + ".bias"] = (outputs,)

    for index, kernel in enumerate(KERNELS):
        base = f"{PREFIX}feature_extractor.conv_layers.{index}"
        shapes[base + ".conv.weight"] = (CONV_CHANNELS, CONV_CHANNELS if index else 1, kernel)
        affine(base + ".layer_norm", CONV_CHANNELS)
    affine(PREFIX + "feature_projection.layer_norm", CONV_CHANNELS)
    affine(PREFIX + "feature_projection.projection", WIDTH, CONV_CHANNELS)
    for index in range(POS_LAYERS):
        name = f"{PREFIX}encoder.pos_conv_embed.layers.{index}.conv"
        shapes[name + ".weight"] = (WIDTH, WIDTH // POS_GROUPS, POS_KERNEL)
        shapes[name + ".bias"] = (WIDTH,)
    affine(PREFIX + "encoder.layer_norm", WIDTH)
    for index in range(BLOCKS):
        base = f"{PREFIX}encoder.layers.{index}."
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            affine(base + "attention." + projection, WIDTH, WIDTH)
        affine(base + "layer_norm", WIDTH)
        affine(base + "final_layer_norm", WIDTH)
        affine(base + "feed_forward.intermediate_dense", FFN_WIDTH, WIDTH)
        affine(base + "feed_forward.output_dense", WIDTH, FFN_WIDTH)
    affine("lm_head", VOCAB_SIZE, WIDTH)
    return shapes
