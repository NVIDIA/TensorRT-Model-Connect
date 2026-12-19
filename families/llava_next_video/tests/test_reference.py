# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the reference input contract without fetching a model."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from families.llava_next_video.reference.adapter import Adapter


@pytest.fixture
def adapter():
    frames = {
        "light": Image.new("RGB", (336, 336), "white"),
        "dark": Image.new("RGB", (336, 336)),
        "short": Image.new("RGB", (336, 335)),
    }
    reference = Adapter.__new__(Adapter)
    reference.host = SimpleNamespace(
        Error=ValueError,
        required=lambda request, key: request[key],
        load_image=frames.__getitem__,
        timed=lambda call: (call(), 1.0),
        invocation=lambda observation, elapsed: observation,
    )
    return reference


def test_reference_frame_order_and_greedy_suffix(adapter):
    adapter.spec = SimpleNamespace(device="cpu", dtype="fp32")
    adapter.processor = Mock()
    adapter.processor.return_value.to.return_value = {"input_ids": np.array([[1, 3]])}
    adapter.processor.tokenizer.decode.return_value = "answer"
    adapter.model = Mock()
    adapter.model.generate.return_value = np.array([[1, 3, 9, 2]])
    request = {"frame_paths": ["light", "dark"], "prompt": "Describe.", "max_new_tokens": 2}
    result = adapter.invoke(request, None)
    video = adapter.processor.call_args.kwargs["videos"]
    assert video.shape == (2, 336, 336, 3)
    assert np.all(video[0] == 255) and np.all(video[1] == 0)
    assert result == {
        "text": "answer",
        "token_ids": [9, 2],
        "prompt_tokens": 2,
        "output_tokens": 2,
    }
    options = adapter.model.generate.call_args.kwargs
    assert not options["do_sample"] and not options["use_cache"] and options["max_new_tokens"] == 2


def test_repeated_image(adapter):
    catalog = Path(__file__).parent / "manifests/llava-next-video-7b.json"
    case = json.loads(catalog.read_text())["testcases"][0]
    assert "frame_paths" not in case and case["num_frames"] == 2
    for image, value in (("light", 255), ("dark", 0)):
        clip = adapter._video({**case, "image_path": image})
        assert clip.shape == (2, 336, 336, 3) and np.all(clip == value)


@pytest.mark.parametrize(
    "request_data",
    [
        {"frame_paths": ["light"]},
        {"frame_paths": ["light", "short"]},
        {"image_path": "light", "num_frames": 4},
    ],
)
def test_invalid_clip(adapter, request_data):
    with pytest.raises(ValueError):
        adapter._video(request_data)
