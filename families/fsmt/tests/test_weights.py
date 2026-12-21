# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.fsmt.config import Config
from families.fsmt.weights import load_weights, weight_shapes

from .test_config import MODEL


def _checkpoint(tmp_path, config):
    arrays = {
        key: np.zeros(shape, dtype=np.float32) for key, shape in weight_shapes(config).items()
    }
    arrays["model.encoder.embed_tokens.weight"][3, 7] = 1
    return tmp_path / "model.safetensors", arrays


def test_uses_saved_positions_and_one_tied_embedding(tmp_path):
    config = Config.parse(MODEL, None, None)
    path, arrays = _checkpoint(tmp_path, config)
    arrays["model.decoder.embed_positions.weight"][2, 1] = 0.25
    save_file(arrays, path)
    result = load_weights(tmp_path, config)
    assert result["model.decoder.embed_positions.weight"][2, 1] == 0.25
    assert result["model.encoder.embed_tokens.weight"][3, 7] == 1


@pytest.mark.parametrize("defect", ["dtype", "shape", "nonfinite", "tie"])
def test_rejects_invalid_weight_before_graph_construction(tmp_path, defect):
    config = Config.parse(MODEL, None, None)
    path, arrays = _checkpoint(tmp_path, config)
    name = "model.decoder.layers.0.fc1.weight"
    if defect == "dtype":
        arrays[name] = arrays[name].astype(np.float16)
    elif defect == "shape":
        arrays[name] = arrays[name].T.copy()
    elif defect == "nonfinite":
        arrays[name][0, 0] = np.inf
    else:
        name = "model.decoder.embed_tokens.weight"
        arrays[name] = np.zeros((config.target_vocab, config.width), dtype=np.float32)
    save_file(arrays, path)
    with pytest.raises(ValueError, match=name):
        load_weights(tmp_path, config)
