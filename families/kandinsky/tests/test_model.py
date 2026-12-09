# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.kandinsky.model import _require_embedding_tables, _require_profile, _runtime_sampling


def test_scheduler_defaults_accept_omission_but_reject_wrong_explicit_type():
    required = {"thresholding": False}
    defaults = {"thresholding": False}
    _require_profile("DDIM", {}, required, defaults)
    _require_profile("DDIM", {"thresholding": False}, required, defaults)
    with pytest.raises(ValueError, match="thresholding"):
        _require_profile("DDIM", {"thresholding": 0}, required, defaults)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
def test_prior_rejects_invalid_normalization_before_engine_build(tmp_path, value):
    weights = tmp_path / "prior.safetensors"
    std = np.ones(768, dtype=np.float32)
    std[0] = value
    save_file({"clip_mean": np.zeros(768, dtype=np.float32), "clip_std": std}, weights)
    with pytest.raises(ValueError, match="prior normalization"):
        _runtime_sampling(weights, {"beta_start": 0.00085, "beta_end": 0.012})


def test_embedding_table_shape_is_checked_before_engine_build(tmp_path):
    weights = tmp_path / "text.safetensors"
    save_file({"token_embedding.weight": np.ones((4, 2), dtype=np.float32)}, weights)
    with pytest.raises(ValueError, match="token_embedding.weight"):
        _require_embedding_tables(weights, {"token_embedding.weight": (5, 2)})
