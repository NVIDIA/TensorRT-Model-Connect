# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.anyflow.checkpoint import load_tensor, open_weights


def test_shards_cannot_escape_checkpoint(tmp_path) -> None:
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embedding": "../outside.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid checkpoint shard"):
        with open_weights(tmp_path, "model"):
            pytest.fail("Checkpoint traversal should fail before opening a shard")


def test_tensor_shape_and_values(tmp_path) -> None:
    save_file(
        {"linear": np.ones((2, 3), dtype=np.float32), "bad": np.array([np.inf], dtype=np.float32)},
        tmp_path / "model.safetensors",
    )
    with open_weights(tmp_path, "model") as checkpoint:
        np.testing.assert_array_equal(load_tensor(checkpoint, "linear", (2, 3)), np.ones((2, 3)))
        with pytest.raises(ValueError, match="shape"):
            load_tensor(checkpoint, "linear", (3, 2))
        with pytest.raises(ValueError, match="non-finite"):
            load_tensor(checkpoint, "bad", (1,))


def test_vae_inventory_rejects_unknown_and_missing_tensors() -> None:
    from families.anyflow.checkpoint import expected_vae_tensors, validate_vae_tensors

    names = expected_vae_tensors()
    assert len(names) == 194
    validate_vae_tensors(names)
    with pytest.raises(ValueError, match="unexpected"):
        validate_vae_tensors(names | {"encoder.unexpected.weight"})
    with pytest.raises(ValueError, match="quant_conv.bias"):
        validate_vae_tensors(names - {"quant_conv.bias"})
