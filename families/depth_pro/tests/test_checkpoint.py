# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int32"])
def test_weight_validation_precedes_cast(tmp_path, dtype):
    np = pytest.importorskip("numpy")
    safetensors = pytest.importorskip("safetensors")
    from safetensors.numpy import save_file

    from families.depth_pro.checkpoint import load_weight

    path = tmp_path / "weights.safetensors"
    save_file({"w": np.ones((2, 1), dtype=dtype)}, path)
    with safetensors.safe_open(path, framework="numpy") as tensors:
        if dtype in ("float64", "int32"):
            with pytest.raises(ValueError, match="expected F16 or F32"):
                load_weight(tensors, "w", (2, 1))
        else:
            loaded = load_weight(tensors, "w", (2, 1))
            assert loaded.dtype == np.float32
            np.testing.assert_array_equal(loaded, [[1], [1]])
            with pytest.raises(ValueError, match="shape"):
                load_weight(tensors, "w", (1, 2))
