# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.tapas.config import TapasConfig


def config():
    return {
        "model_type": "tapas",
        "architectures": ["TapasForQuestionAnswering"],
        "vocab_size": 30522,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "max_position_embeddings": 1024,
        "type_vocab_sizes": [3, 256, 256, 2, 256, 256, 10],
        "max_num_rows": 64,
        "max_num_columns": 32,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "reset_position_index_per_cell": True,
        "select_one_column": True,
        "allow_empty_column_selection": False,
        "num_aggregation_labels": 4,
        "aggregation_labels": {"0": "NONE", "1": "SUM", "2": "AVERAGE", "3": "COUNT"},
        "no_aggregation_label_index": 0,
        "temperature": 0.0352513,
        "pad_token_id": 0,
    }


def test_wtq_topology():
    parsed = TapasConfig.parse(config())
    assert parsed.hidden_size // parsed.num_attention_heads == 64
    assert parsed.layer_norm_eps == pytest.approx(1e-12)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_hidden_layers", True),
        ("num_attention_heads", 7),
        ("max_num_rows", 1 << 40),
        ("type_vocab_sizes", [3, 256, 256, 2, 256, 256, 4]),
        ("reset_position_index_per_cell", 1),
        ("allow_empty_column_selection", None),
        ("layer_norm_eps", 1e-100),
        ("temperature", float("inf")),
        ("aggregation_labels", {"0": "SUM", "1": "NONE", "2": "AVERAGE", "3": "COUNT"}),
    ],
)
def test_reject_unsupported_graph_configuration(field, value):
    data = config()
    data[field] = value
    with pytest.raises(ValueError, match=field):
        TapasConfig.parse(data)


def test_duplicate_checkpoint_config_key_is_rejected(tmp_path):
    from families.tapas.config import read_config

    import json

    path = tmp_path / "config.json"
    source = json.dumps(config())
    path.write_text('{"model_type":"bert",' + source[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key.*model_type"):
        read_config(path)
