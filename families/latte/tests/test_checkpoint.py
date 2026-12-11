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


def test_default_weights_ignore_unselected_variant(tmp_path):
    from contextlib import ExitStack

    import numpy as np
    from safetensors.numpy import save_file

    from families.latte.checkpoint import Weights

    directory = tmp_path / "transformer"
    directory.mkdir()
    save_file(
        {"weight": np.array([7], dtype=np.float32)},
        directory / "diffusion_pytorch_model.safetensors",
    )
    save_file(
        {"weight": np.array([9], dtype=np.float16)},
        directory / "diffusion_pytorch_model.fp16.safetensors",
    )
    with ExitStack() as stack:
        weights = Weights(stack, directory, {"weight": (1,)})
        assert weights["weight"].tolist() == [7]


def test_weight_index_selects_only_its_shards(tmp_path):
    import json
    from contextlib import ExitStack

    import numpy as np
    from safetensors.numpy import save_file

    from families.latte.checkpoint import Weights

    directory = tmp_path / "text_encoder"
    directory.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file({"weight": np.array([7], dtype=np.float32)}, directory / shard)
    save_file({"weight": np.array([9], dtype=np.float16)}, directory / "model.fp16.safetensors")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard}}), encoding="utf-8"
    )
    with ExitStack() as stack:
        weights = Weights(stack, directory, {"weight": (1,)})
        assert weights["weight"].tolist() == [7]


def test_weight_index_precedence_matches_component_loader(tmp_path):
    import json
    from contextlib import ExitStack

    import numpy as np
    from safetensors.numpy import save_file

    from families.latte.checkpoint import Weights

    cases = (
        ("transformer", "diffusion_pytorch_model", 7),
        ("vae", "diffusion_pytorch_model", 7),
        ("text_encoder", "model", 9),
    )
    for component, prefix, expected in cases:
        directory = tmp_path / component
        directory.mkdir()
        direct = f"{prefix}.safetensors"
        shard = f"{prefix}-00001-of-00001.safetensors"
        save_file({"weight": np.array([9], dtype=np.float32)}, directory / direct)
        save_file({"weight": np.array([7], dtype=np.float32)}, directory / shard)
        (directory / f"{direct}.index.json").write_text(
            json.dumps({"weight_map": {"weight": shard}}), encoding="utf-8"
        )
        with ExitStack() as stack:
            weights = Weights(stack, directory, {"weight": (1,)})
            assert weights["weight"].tolist() == [expected], component
