# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from families.modernvbert.model import VOCABULARY, _check_fields, _query_weights
from families.modernvbert.weights import _validate


@pytest.mark.parametrize("raw", [768.0, True, "768"])
def test_config_does_not_coerce_integer_fields(raw):
    with pytest.raises(ValueError, match="hidden_size"):
        _check_fields({"hidden_size": raw}, {"hidden_size": 768}, "text")


def test_reader_rejects_missing_dtype_and_shape(tmp_path):
    from safetensors import safe_open

    path = tmp_path / "test.safetensors"
    save_file(
        {
            "correct": torch.zeros(2, 3, dtype=torch.bfloat16),
            "wrong_type": torch.zeros(2, 3, dtype=torch.float32),
        },
        path,
    )
    with safe_open(path, framework="pt", device="cpu") as source:
        _validate(source, {"correct": (2, 3)})
        with pytest.raises(ValueError, match="Missing.*absent"):
            _validate(source, {"absent": (2, 3)})
        with pytest.raises(ValueError, match="correct must be BF16 with shape"):
            _validate(source, {"correct": (3, 2)})
        with pytest.raises(ValueError, match="wrong_type must be BF16 with shape"):
            _validate(source, {"wrong_type": (2, 3)})


def test_query_lookup_rejects_negative_weights_before_build(tmp_path):
    root = tmp_path / "query_0_VSPLADEStaticEmbedding"
    root.mkdir()
    weights = torch.zeros(VOCABULARY, dtype=torch.float32)
    weights[0] = 0.25
    save_file({"weight": weights}, root / "model.safetensors")
    assert np.frombuffer(_query_weights(tmp_path), "<f4")[0] == 0.25
    weights[1] = -1
    save_file({"weight": weights}, root / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid V-SPLADE query lookup table"):
        _query_weights(tmp_path)
