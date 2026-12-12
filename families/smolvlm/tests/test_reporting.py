# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
from PIL import Image

from families.smolvlm.tests import test_e2e as e2e
from tools import e2e_evidence as evidence


def test_each_request_asset_displays_the_pixels_passed_to_the_runner(tmp_path):
    recorder = evidence.Evidence(tmp_path / "report", family="smolvlm", case="request-media",
                                 source_revision="a" * 40, roots=(tmp_path,))
    token = evidence._ACTIVE.set(recorder)
    try:
        images = e2e._images(tmp_path, "data/test_img.jpeg")
    finally:
        evidence._ACTIVE.reset(token)
    requests = e2e._runner_requests(images)
    referenced = set()
    for messages, request in zip(e2e.REQUESTS, requests, strict=True):
        for message, prepared in zip(messages, request["messages"], strict=True):
            for part, item in zip(message["content"], prepared["content"], strict=True):
                if part["type"] != "image":
                    continue
                name = part["asset"]
                referenced.add(name)
                pixels = np.fromfile(Path(item["path"]), dtype=np.uint8)
                saved = recorder.directory / recorder.data["inputs"][name]["artifact"]
                with Image.open(saved) as image:
                    assert image.size == (item["width"], item["height"])
                    np.testing.assert_array_equal(np.asarray(image).ravel(), pixels)
    assert referenced == {"photo", "mirror", "strip"}
