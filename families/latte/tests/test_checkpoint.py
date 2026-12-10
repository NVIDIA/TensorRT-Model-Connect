# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from tempfile import TemporaryDirectory


def test_topology_field_requires_the_declared_type():
    from families.latte.checkpoint import check_fields

    for value in (True, 1.0, "1", None):
        try:
            check_fields({"patch_size": value}, {"patch_size": 1}, "transformer")
        except ValueError as error:
            assert "transformer.patch_size" in str(error)
        else:
            raise AssertionError(f"accepted the invalid patch size {value!r}")


def test_duplicate_configuration_keys_are_rejected():
    from families.latte.checkpoint import read_config

    with TemporaryDirectory() as temp:
        path = Path(temp) / "config.json"
        path.write_text('{"sample_size":64,"sample_size":32}', encoding="utf-8")
        try:
            read_config(path)
        except ValueError as error:
            assert "duplicate JSON key" in str(error)
        else:
            raise AssertionError("accepted duplicate configuration keys")


def test_diffusion_builder_rejects_dynamic_kv_cache_before_checkpoint_io():
    import pytest

    from tensorrt_model_connect import BuildRequest

    from families.latte.model import build

    request = BuildRequest(
        model_dir=Path("nonexistent"),
        output_path=Path("unused.bundle"),
        family="latte",
        task="text_to_video",
        precision="fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="latte does not support dynamic_kv_cache"):
        build(request, None)
