# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest


def _request(**overrides):
    args = dict(task="images_text_to_image_edit", precision="bf16", backend="trt",
                max_batch_size=1, tensor_parallel_size=1, context_parallel_size=1,
                image_height=None, image_width=None, max_sequence_length=None,
                quantization=None, fp32_layers=None, dynamic_kv_cache=False,
                video_num_frames=None, mtp_seq_len=None, graph_transform=None)
    return SimpleNamespace(**(args | overrides))


@pytest.mark.parametrize("height,width", [(None, None), (256, 512), (512, 1024)])
def test_valid_profile(height, width):
    from families.omnigen.model import _profile

    assert _profile(height, width) == (height or 512, width or 512)


@pytest.mark.parametrize("overrides", [
    {"image_height": 512},
    {"image_height": 0, "image_width": 512},
    {"image_height": 513, "image_width": 512},
    {"precision": "fp16"},
    {"max_batch_size": 2},
    {"max_sequence_length": 130},
    {"fp32_layers": ["layers.0"]},
    {"quantization": "nvfp4"},
    {"quantization": "int8"},
])
def test_unimplemented_profiles_reject(overrides):
    from families.omnigen.model import build

    with pytest.raises(ValueError, match="OmniGen"):
        build(_request(**overrides), None)


def test_runtime_sized_kv_is_rejected():
    from families.omnigen.model import build

    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(_request(dynamic_kv_cache=True), None)


def test_duplicate_checkpoint_configuration_fields_are_rejected(tmp_path):
    from families.omnigen.model import _read

    (tmp_path / "config.json").write_text('{"hidden_size": 1, "hidden_size": 3072}')
    with pytest.raises(ValueError, match="duplicate field hidden_size"):
        _read(tmp_path, "config.json", {"hidden_size": 3072})
