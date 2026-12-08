# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint configuration for the supported BigBird encoder."""

import json
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe


MAX_SEQUENCE = 4096


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"Duplicate BigBird config field: {name}")
        fields[name] = value
    return fields


def read_config(root: Path) -> dict:
    config = json.loads(
        (root / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
    )
    if not isinstance(config, dict) or describe(ModelMetadata(config, {})) is None:
        raise ValueError("Expected a BigBirdForPreTraining checkpoint")
    expected = {
        "attention_type": "block_sparse",
        "block_size": 64,
        "hidden_act": "gelu_new",
        "num_random_blocks": 3,
        "position_embedding_type": "absolute",
        "rescale_embeddings": False,
        "use_bias": True,
    }
    for field, value in expected.items():
        actual = config.get(field)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unsupported BigBird {field}: {actual!r}")
    if config.get("tie_word_embeddings", True) is not True:
        raise ValueError("BigBird requires tie_word_embeddings")
    for name in ("is_decoder", "add_cross_attention"):
        if config.get(name, False) is not False:
            raise ValueError(f"BigBird does not support {name}")
    # The qualified checkpoint's graph dimensions also bound graph construction
    # and the runtime's maximum input and output allocation.
    for field, value in {
        "hidden_size": 768,
        "intermediate_size": 3072,
        "max_position_embeddings": MAX_SEQUENCE,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "type_vocab_size": 2,
        "vocab_size": 50358,
    }.items():
        if type(config.get(field)) is not int or config[field] != value:
            raise ValueError(f"Unsupported BigBird {field}: {config.get(field)!r}")
    epsilon = config.get("layer_norm_eps")
    if type(epsilon) not in (int, float) or epsilon != 1e-12:
        raise ValueError(f"Unsupported BigBird layer_norm_eps: {epsilon!r}")
    return config
