# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.time_series_transformer.model import (
    _PROFILE,
    load_weights,
    validate_config,
    weight_shapes,
)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("d_model", 26.0),
        ("scaling", 1),
        ("lags_sequence", [True] + _PROFILE["lags_sequence"][1:]),
        ("minimum_scale", None),
        ("num_static_real_features", 0),
        ("default_scale", 1.0),
    ],
)
def test_config_rejects_wrong_profile(tmp_path, field, invalid):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_PROFILE), encoding="utf-8")
    validate_config(path)
    path.write_text(json.dumps({**_PROFILE, field: invalid}), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        validate_config(path)


def test_config_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"d_model": 13, "d_model": 26}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate checkpoint config key: d_model"):
        validate_config(path)


@pytest.mark.parametrize("invalid", ["dtype", "shape", "nonfinite", "missing"])
def test_checkpoint_layout_is_validated(tmp_path, invalid):
    path = tmp_path / "model.safetensors"
    tensors = {name: np.zeros(shape, dtype=np.float32) for name, shape in weight_shapes().items()}
    save_file(tensors, path)
    assert load_weights(path).keys() == tensors.keys()
    name = "model.embedder.embedders.0.weight"
    if invalid == "dtype":
        tensors[name] = tensors[name].astype(np.float16)
    elif invalid == "shape":
        tensors[name] = tensors[name].T.copy()
    elif invalid == "nonfinite":
        tensors[name][0, 0] = np.inf
    else:
        del tensors[name]
    save_file(tensors, path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_weights(path)
