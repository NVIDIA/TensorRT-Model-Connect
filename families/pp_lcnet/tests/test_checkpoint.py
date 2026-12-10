# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


def test_fold_batchnorm_preserves_negative_gain_and_epsilon():
    from families.pp_lcnet.checkpoint import fold_batchnorm

    kernel = np.array([[[[2.0]]], [[[4.0]]]], dtype=np.float32)
    gain = np.array([-3.0, 1.0], dtype=np.float32)
    offset = np.array([0.0, -1.0], dtype=np.float32)
    mean = np.array([1.0, 2.0], dtype=np.float32)
    variance = np.array([0.0, 4.0], dtype=np.float32)
    folded_kernel, folded_bias = fold_batchnorm(kernel, gain, offset, mean, variance)
    original = gain * (kernel[:, 0, 0, 0] * 0.25 - mean) / np.sqrt(variance + 1e-5) + offset
    np.testing.assert_allclose(folded_kernel[:, 0, 0, 0] * 0.25 + folded_bias, original, rtol=1e-6)


@pytest.mark.parametrize("variance", [-1.0, float("inf")])
def test_batchnorm_rejects_invalid_running_variance(variance):
    from families.pp_lcnet.checkpoint import fold_batchnorm

    one = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="variance"):
        fold_batchnorm(
            one.reshape(1, 1, 1, 1), one, one, one, np.array([variance], dtype=np.float32)
        )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (np.zeros((2, 1), np.float16), "FP32"),
        (np.zeros((1, 2), np.float32), "shape"),
        (np.full((2, 1), np.nan, np.float32), "nonfinite"),
    ],
)
def test_weight_header_and_values_are_validated(tmp_path, data, message):
    from safetensors.numpy import save_file

    from families.pp_lcnet.checkpoint import Checkpoint

    path = tmp_path / "model.safetensors"
    save_file({"projection": data}, path)
    with pytest.raises(ValueError, match=message):
        Checkpoint(path).tensor("projection", (2, 1))


@pytest.mark.parametrize("name", ["config.json", "preprocessor_config.json"])
def test_checkpoint_metadata_rejects_duplicate_keys(tmp_path, name):
    from families.pp_lcnet.checkpoint import _read_object

    metadata = tmp_path / name
    metadata.write_text('{"resize_short": 128, "resize_short": 256}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*resize_short"):
        _read_object(metadata)


def test_reference_generator_resolves_the_pinned_snapshot(tmp_path):
    from families.pp_lcnet.tests.generate_reference import reference_snapshot

    pinned = "2" * 40
    repo_cache = tmp_path / "models--test--pp-lcnet"
    for revision in (pinned, "3" * 40):
        (repo_cache / "snapshots" / revision).mkdir(parents=True)
    assert reference_snapshot({"hf_id": "test/pp-lcnet", "hf_revision": pinned}, tmp_path) == (
        repo_cache / "snapshots" / pinned
    )
