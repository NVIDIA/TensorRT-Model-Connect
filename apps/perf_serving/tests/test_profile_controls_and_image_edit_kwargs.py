# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for serving profile build-setting filtering and image-edit pipeline parameter routing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from trtmc_perf_serving.backends.reference.media import Diffusion
from trtmc_perf_serving.profiles import _testcase_control_defaults


def test_testcase_control_defaults_limits_build_geometry_to_generate_image() -> None:
    model = SimpleNamespace(
        build_settings={"image_height": 512, "image_width": 512, "max_sequence_length": 128},
        testcases=({"name": "default", "seed": 7},),
    )
    non_gen = _testcase_control_defaults(model, "default", operation="matte")
    assert "height" not in non_gen and "width" not in non_gen
    assert non_gen["seed"] == 7

    gen = _testcase_control_defaults(model, "default", operation="generate_image")
    assert gen["height"] == 512 and gen["width"] == 512 and gen["seed"] == 7


def test_diffusion_routes_input_images_and_maps_cfg_scale(tmp_path: Path) -> None:
    img_path = tmp_path / "src.png"
    Image.new("RGB", (16, 16), color=(128, 64, 32)).save(img_path)

    captured: list[dict] = []

    def _run_case(parameters: set[str], request: dict) -> dict:
        captured.clear()
        backend = object.__new__(Diffusion)
        backend.spec = SimpleNamespace(device="cpu", dtype=None)
        backend.parameters = parameters

        def _fake_pipe(**kwargs):
            captured.append(kwargs)
            return SimpleNamespace(images=np.zeros((1, 16, 16, 3), dtype=np.float32))

        backend.pipe = _fake_pipe
        backend.invoke(request, tmp_path / "out")
        return captured[0]

    # JoyAI-style pipeline: accepts guidance_scale and translates cfg_scale when guidance_scale is absent.
    joyai_kwargs = _run_case(
        {
            "prompt",
            "image",
            "height",
            "width",
            "num_inference_steps",
            "guidance_scale",
            "generator",
            "output_type",
        },
        {
            "prompt": "make the ball blue",
            "height": 512,
            "width": 512,
            "num_steps": 4,
            "cfg_scale": 4.0,
            "image_path": str(img_path),
            "seed": 1,
        },
    )
    assert joyai_kwargs["guidance_scale"] == 4.0
    assert isinstance(joyai_kwargs["image"], Image.Image)

    # OmniGenPipeline-style signature: accepts input_images list instead of image.
    omnigen_kwargs = _run_case(
        {
            "prompt",
            "input_images",
            "height",
            "width",
            "num_inference_steps",
            "guidance_scale",
            "generator",
            "output_type",
        },
        {
            "prompt": "make the ball blue",
            "height": 512,
            "width": 512,
            "num_steps": 4,
            "guidance_scale": 3.5,
            "image_path": str(img_path),
            "seed": 1,
        },
    )
    assert "image" not in omnigen_kwargs
    assert (
        isinstance(omnigen_kwargs["input_images"], list)
        and len(omnigen_kwargs["input_images"]) == 1
    )
    assert omnigen_kwargs["height"] == 512 and omnigen_kwargs["width"] == 512
