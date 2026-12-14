# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json
import pytest
from tensorrt_model_connect import BuildRequest
from families.pp_ocrv6_rec.model import build


@pytest.mark.parametrize("change", [{"precision": "fp16"}, {"dynamic_kv_cache": True},
    {"max_batch_size": 2}, {"tensor_parallel_size": 2}, {"context_parallel_size": 2},
    {"image_width": 640}, {"image_height": 32}, {"max_sequence_length": 40}])
def test_unimplemented_profiles_are_rejected(tmp_path, change):
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="pp_ocrv6_rec", task="images_text_to_text", precision="fp32")
    with pytest.raises(NotImplementedError):
        build(replace(request, **change), None)


@pytest.mark.parametrize(("field", "value"), [
    ("image_mean", [0, 0, 0]),
    ("image_std", [1, 1, 1]),
    ("rescale_factor", 1),
    ("resample", 3),
])
def test_unsupported_preprocessing_is_rejected(tmp_path, field, value):
    config = {"model_type": "pp_ocrv6_small_rec", "head_out_channels": 2}
    (tmp_path / "config.json").write_text(json.dumps(config))
    profile = {
        "character_list": ["blank", "a"],
        "size": {"height": 48, "width": 320},
        "pad_size": {"height": 48, "width": 320},
        **dict.fromkeys(("do_resize", "do_convert_rgb", "do_rescale", "do_normalize", "do_pad"), True),
        field: value,
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(profile))
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "model.bundle",
        family="pp_ocrv6_rec", task="images_text_to_text", precision="fp32")
    with pytest.raises(NotImplementedError, match=field):
        build(request, None)
