# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Topology and generation contract of the English 2.6B checkpoint."""

import json
import re

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 1920
MAX_FRAMES = 750
TEXT_WIDTH = 2048
VOCAB_SIZE = 4001
AUDIO_BOS = 2048
TEXT_BOS = 48000
CODEBOOKS = 32
CODEBOOK_SIZE = 2048
TEXT_LAYERS = 48
TEXT_WINDOW = 375
MIMI_WINDOW = 250
METASPACE = "\u2581"


def read_json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate Kyutai configuration key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid Kyutai JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_constant=reject_constant)


def _exact_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _exact_value(a, e) for a, e in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _exact_value(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def check_values(data, expected):
    for key, value in expected.items():
        actual = data.get(key)
        if key not in data or not _exact_value(actual, value):
            raise ValueError(f"Kyutai requires {key}={value!r}")


def validate_checkpoint(root):
    config = read_json(root / "config.json")
    check_values(config, {
        "architectures": ["KyutaiSpeechToTextForConditionalGeneration"],
        "model_type": "kyutai_speech_to_text", "attention_dropout": 0.0,
        "frame_size": FRAME_SAMPLES, "num_codebooks": CODEBOOKS,
        "codebook_vocab_size": CODEBOOK_SIZE + 1, "vocab_size": VOCAB_SIZE,
        "audio_bos_token_id": AUDIO_BOS, "bos_token_id": TEXT_BOS,
        "audio_pad_token_id": 69569, "pad_token_id": 3, "hidden_size": TEXT_WIDTH,
        "hidden_act": "silu", "ffn_dim": 11264, "num_hidden_layers": TEXT_LAYERS,
        "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 64,
        "sliding_window": TEXT_WINDOW, "max_position_embeddings": MAX_FRAMES,
        "rms_norm_eps": 1e-8, "rope_theta": 100000.0,
        "use_cache": True, "tie_word_embeddings": False,
    })
    if config.get("rope_scaling") is not None or config.get("rope_parameters") is not None:
        raise ValueError("Kyutai requires an unscaled rotary embedding")
    check_values(config["codec_config"], {
        "model_type": "mimi", "sampling_rate": SAMPLE_RATE, "audio_channels": 1,
        "attention_bias": False, "attention_dropout": 0.0, "head_dim": 64,
        "hidden_size": 512, "intermediate_size": 2048, "num_attention_heads": 8,
        "num_key_value_heads": 8, "num_hidden_layers": 8, "num_filters": 64,
        "num_residual_layers": 1, "compress": 2, "dilation_growth_rate": 2,
        "kernel_size": 7, "last_kernel_size": 3, "residual_kernel_size": 3,
        "upsampling_ratios": [8, 6, 5, 4], "upsample_groups": 512,
        "pad_mode": "constant", "use_causal_conv": True, "use_conv_shortcut": False,
        "hidden_act": "gelu", "norm_eps": 1e-5, "rope_theta": 10000.0,
        "max_position_embeddings": 8000, "sliding_window": MIMI_WINDOW,
        "codebook_dim": 256, "codebook_size": CODEBOOK_SIZE,
        "num_quantizers": CODEBOOKS, "num_semantic_quantizers": 1,
        "vector_quantization_hidden_dimension": 256,
    })
    if config["codec_config"].get("rope_scaling") is not None:
        raise ValueError("Mimi requires an unscaled rotary embedding")
    check_values(read_json(root / "preprocessor_config.json"), {
        "feature_extractor_type": "KyutaiSpeechToTextFeatureExtractor",
        "sampling_rate": SAMPLE_RATE, "feature_size": 1, "audio_delay_seconds": 2.5,
        "audio_silence_prefix_seconds": 1.0, "padding_value": 0.0, "padding_side": "right",
    })
    generation = read_json(root / "generation_config.json")
    expected = {
        "audio_window_size": 1, "bos_token_id": TEXT_BOS, "pad_token_id": 3,
        "cache_implementation": "sliding_window", "codec_cache_implementation": "sliding_window",
        "codec_use_cache": True,
    }
    check_values(generation, expected)
    unsupported = generation.keys() - expected.keys() - {"transformers_version"}
    if unsupported:
        raise ValueError(f"Unsupported Kyutai generation options: {sorted(unsupported)}")


def tokenizer_pieces(path):
    data = read_json(path)
    check_values(data["model"], {"type": "Unigram", "unk_id": 0, "byte_fallback": True})
    check_values(data["decoder"], {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": METASPACE}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    })
    pieces = [entry[0] for entry in data["model"]["vocab"]]
    specials = ["<unk>", "<s>", "</s>", "<pad>"]
    actual_specials = [(entry["id"], entry["content"]) for entry in data["added_tokens"]
                       if entry["special"] is True]
    if (
        len(pieces) != VOCAB_SIZE - 1 or len(set(pieces)) != len(pieces)
        or any(type(piece) is not str or not piece or "\0" in piece for piece in pieces)
        or pieces[:4] != specials or actual_specials != list(enumerate(specials))
        or pieces[4:260] != [f"<0x{byte:02X}>" for byte in range(256)]
        or any(re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece) for piece in pieces[260:])
    ):
        raise ValueError("Kyutai tokenizer vocabulary does not match its ID and byte layout")
    return pieces
