# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import shutil

import pytest

from .checkpoint_identity import verify_pinned_copy


@pytest.mark.parametrize("mutation", [None, "changed", "missing", "alternate_weights"])
def test_pinned_checkpoint_copy(tmp_path, mutation):
    cached, copy = tmp_path / "snapshots" / "revision", tmp_path / "copy"
    cached.mkdir(parents=True)
    for name, content in [("config.json", b"{}"), ("pytorch_model.bin", b"weights")]:
        (cached / name).write_bytes(content)
    shutil.copytree(cached, copy)
    if mutation == "changed":
        (copy / "pytorch_model.bin").write_bytes(b"altered")
    elif mutation == "missing":
        (copy / "config.json").unlink()
    elif mutation == "alternate_weights":
        (copy / "model.safetensors").write_bytes(b"other")
    if mutation:
        with pytest.raises(AssertionError, match="checkpoint input"):
            verify_pinned_copy(copy, cached)
    else:
        assert verify_pinned_copy(copy, cached) == copy
