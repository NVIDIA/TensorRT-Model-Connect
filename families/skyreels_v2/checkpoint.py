# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Diffusers checkpoint topology before loading weights."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


HIDDEN = 5120
HEADS = 40
HEAD_DIM = 128
FFN_DIM = 13824
BLOCKS = 40
TEXT_DIM = 4096
FREQ_DIM = 256
NORM_EPS = 1e-6

TRANSFORMER_CONTRACT = {
    "_class_name": "SkyReelsV2Transformer3DModel",
    "added_kv_proj_dim": None,
    "attention_head_dim": HEAD_DIM,
    "cross_attn_norm": True,
    "eps": NORM_EPS,
    "ffn_dim": FFN_DIM,
    "freq_dim": FREQ_DIM,
    "image_dim": None,
    "in_channels": 16,
    "inject_sample_info": False,
    "num_attention_heads": HEADS,
    "num_frame_per_block": 1,
    "num_layers": BLOCKS,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "pos_embed_seq_len": None,
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 1024,
    "text_dim": TEXT_DIM,
}

PIPELINE_CONTRACT = {
    "_class_name": "SkyReelsV2Pipeline",
    "scheduler": ["diffusers", "UniPCMultistepScheduler"],
    "text_encoder": ["transformers", "UMT5EncoderModel"],
    "tokenizer": ["transformers", "T5TokenizerFast"],
    "transformer": ["diffusers", "SkyReelsV2Transformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
}

TEXT_CONTRACT = {
    "architectures": ["UMT5EncoderModel"],
    "model_type": "umt5",
    "d_ff": 10240,
    "d_kv": 64,
    "d_model": TEXT_DIM,
    "num_heads": 64,
    "num_layers": 24,
    "relative_attention_max_distance": 128,
    "relative_attention_num_buckets": 32,
    "scalable_attention": True,
    "is_gated_act": True,
    "feed_forward_proj": "gated-gelu",
    "dense_act_fn": "gelu_new",
    "layer_norm_epsilon": NORM_EPS,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "vocab_size": 256384,
}

VAE_CONTRACT = {
    "_class_name": "AutoencoderKLWan",
    "attn_scales": [],
    "base_dim": 96,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "temperal_downsample": [False, True, True],
    "z_dim": 16,
}

SCHEDULER_CONTRACT = {
    "_class_name": "UniPCMultistepScheduler",
    "disable_corrector": [],
    "final_sigmas_type": "zero",
    "flow_shift": 1.0,
    "lower_order_final": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "solver_order": 2,
    "solver_p": None,
    "solver_type": "bh2",
    "steps_offset": 0,
    "thresholding": False,
    "timestep_spacing": "linspace",
    "use_flow_sigmas": True,
}


def read_json(path: Path) -> dict[str, Any]:
    return parse_json(path.read_bytes(), path)


def parse_json(source: bytes, path: Path) -> dict[str, Any]:
    def object_from_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate key {key!r}")
            result[key] = value
        return result

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{path}: nonfinite number {value!r}")
        return result

    data = json.loads(
        source.decode("utf-8"),
        object_pairs_hook=object_from_pairs,
        parse_float=finite_float,
        parse_constant=finite_float,
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _exact_match(value, expected) -> bool:
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _exact_match(a, b) for a, b in zip(value, expected, strict=True)
        )
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _exact_match(value[key], child) for key, child in expected.items()
        )
    return value == expected


def validate_fields(data: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        if key not in data or not _exact_match(data[key], value):
            raise ValueError(f"{label}.{key}: expected {value!r}, got {data.get(key)!r}")


def _validate_optional_fields(data: dict, expected: dict, label: str) -> None:
    validate_fields(data, {key: val for key, val in expected.items() if key in data}, label)


def validate_scheduler(data: dict) -> None:
    label = "scheduler/scheduler_config.json"
    validate_fields(data, SCHEDULER_CONTRACT, label)
    _validate_optional_fields(
        data,
        {
            "use_karras_sigmas": False,
            "use_exponential_sigmas": False,
            "use_beta_sigmas": False,
            "use_dynamic_shifting": False,
            "rescale_betas_zero_snr": False,
            "shift_terminal": None,
        },
        label,
    )


def validate_vae(vae: dict) -> None:
    label = "vae/config.json"
    validate_fields(vae, VAE_CONTRACT, label)
    _validate_optional_fields(
        vae,
        {
            "is_residual": False,
            "in_channels": 3,
            "out_channels": 3,
            "patch_size": None,
            "scale_factor_temporal": 4,
            "scale_factor_spatial": 8,
        },
        label,
    )
    if vae.get("decoder_base_dim") is not None:
        validate_fields(vae, {"decoder_base_dim": 96}, label)
    for key in ("latents_mean", "latents_std"):
        values = vae.get(key)
        if (
            not isinstance(values, list)
            or len(values) != 16
            or any(
                type(value) not in (int, float) or not -1000.0 <= value <= 1000.0
                for value in values
            )
        ):
            raise ValueError(f"{label}: invalid {key}")
    if any(value < 1e-6 for value in vae["latents_std"]):
        raise ValueError(f"{label}: latents_std must be positive and at least 1e-6")


def validate_checkpoint(root: Path) -> dict:
    for relpath, contract in (
        ("model_index.json", PIPELINE_CONTRACT),
        ("transformer/config.json", TRANSFORMER_CONTRACT),
        ("text_encoder/config.json", TEXT_CONTRACT),
    ):
        validate_fields(read_json(root / relpath), contract, relpath)
    validate_scheduler(read_json(root / "scheduler/scheduler_config.json"))
    vae = read_json(root / "vae/config.json")
    validate_vae(vae)
    return vae


def validate_tokenizer(data: dict) -> None:
    label = "tokenizer/tokenizer.json"
    model = data.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{label}: missing model")
    validate_fields(model, {"type": "Unigram", "unk_id": 3, "byte_fallback": False}, label)
    validate_fields(
        data,
        {
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": True,
            },
            "normalizer": {
                "type": "Sequence",
                "normalizers": [{"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}],
            },
        },
        label,
    )
    vocab = model.get("vocab")
    added = data.get("added_tokens")
    if not isinstance(vocab, list) or len(vocab) != 256300:
        raise ValueError(f"{label}: wrong vocabulary size")
    if not isinstance(added, list) or len(added) != 304:
        raise ValueError(f"{label}: wrong added token count")
    pieces = set()
    for entry in vocab:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"{label}: invalid vocabulary entry")
        piece, score = entry
        if (
            not isinstance(piece, str)
            or not piece
            or len(piece.encode("utf-8")) > 1024
            or piece in pieces
            or type(score) not in (int, float)
            or not -1e6 <= score <= 1e6
        ):
            raise ValueError(f"{label}: invalid vocabulary piece or score")
        pieces.add(piece)
    ids = set()
    for entry in added:
        token_id = entry.get("id") if isinstance(entry, dict) else None
        if type(token_id) is not int or not 0 <= token_id < len(vocab) or token_id in ids:
            raise ValueError(f"{label}: invalid added token ID")
        ids.add(token_id)
        validate_fields(
            entry,
            {
                "content": vocab[token_id][0],
                "normalized": False,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "special": True,
            },
            label,
        )
    if tuple(vocab[i][0] for i in (0, 1, 3)) != ("<pad>", "</s>", "<unk>"):
        raise ValueError(f"{label}: invalid pad, EOS or unknown token")
    post = data.get("post_processor")
    if not isinstance(post, dict):
        raise ValueError(f"{label}: invalid post processor")
    validate_fields(
        post,
        {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
        label,
    )
