# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build


@pytest.mark.parametrize(("field", "value", "message"), [
    ("image_width", 360, "image sides"),
    ("image_height", 832, "image sides"),
    ("precision", "fp16", "requires fp32"),
    ("precision", "bf16", "requires fp32"),
    ("max_batch_size", 2, "batch of one"),
    ("quantization", "fp8", "unquantized"),
    ("video_num_frames", 2, "sequence, video"),
])
def test_unsupported_build_options_fail_before_checkpoint_loading(field, value, message):
    from families.marigold.model import build as build_family

    request = BuildRequest(
        model_dir=Path("unavailable"), output_path=Path("unused"),
        family="marigold", task="images_text_to_image_edit", precision="fp32",
    )
    with pytest.raises(ValueError, match=message):
        build_family(replace(request, **{field: value}), None)


def test_checkpoint_layout_rejects_lighting(tmp_path):
    (tmp_path / "model_index.json").write_text(
        '{"_class_name":"MarigoldIntrinsicsPipeline","prediction_type":"intrinsics",'
        '"target_properties":{"target_names":["albedo","diffuse","residual"]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="appearance checkpoint"):
        build(BuildRequest(
            model_dir=tmp_path, output_path=tmp_path / "unused.bundle",
            family="marigold", task="images_text_to_image_edit", precision="fp32",
        ))


@pytest.mark.parametrize(("source", "message"), [
    ('{"heads": [5.0, 10]}', "Unsupported Marigold option heads"),
    ('{"heads": [5, 10], "heads": [5, 10]}', "Duplicate Marigold option heads"),
])
def test_config_rejects_noncanonical_metadata(tmp_path, source, message):
    from families.marigold.model import _check_config

    path = tmp_path / "config.json"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _check_config(path, {"heads": [5, 10]})


@pytest.mark.parametrize(("name", "shape", "message"), [
    ("weight", (3, 2), "invalid weight shape"),
    ("other", (2, 3), "missing weight"),
])
def test_safetensors_header_rejects_a_wrong_layout(tmp_path, name, shape, message):
    import numpy as np
    from safetensors.numpy import save_file

    from families.marigold.model import _weights

    path = tmp_path / "checkpoint.safetensors"
    save_file({name: np.zeros(shape, dtype=np.float32)}, path)
    with pytest.raises(ValueError, match=message):
        _weights(path, {"weight": (2, 3)})
