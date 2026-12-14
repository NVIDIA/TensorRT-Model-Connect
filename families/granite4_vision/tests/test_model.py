# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.granite4_vision.model import build
from families.granite4_vision.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "FP32"),
        ({"image_width": 980}, "384x384"),
        ({"max_sequence_length": 64}, "512-token"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="granite4_vision",
            task="images_text_to_text",
            precision="fp32",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


@pytest.mark.parametrize("task", ["images_text_to_text", "vision_language_generation"])
def test_both_build_task_names_select_the_same_image_profile(tmp_path, task):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "unused.bundle",
        family="granite4_vision",
        task=task,
        precision="fp32",
        image_width=16,
    )
    with pytest.raises(ValueError, match="384x384"):
        build(request, None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.text_model"):
        Graph(None, {}).weight("model.text_model.embed_tokens.weight")
