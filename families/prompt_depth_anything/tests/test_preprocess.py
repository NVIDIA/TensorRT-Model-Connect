# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope="module")
def native_processor(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    temp = tmp_path_factory.mktemp("prompt-depth-processor")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/prompt_depth_anything/runtime/image_preprocess.h"
#include <algorithm>
using namespace trtmc::prompt_depth_anything;
extern "C" int preprocess(const float* source, int height, int width, float* output) {
    try {
        auto values = preprocess_prompt_depth_anything_image(source, height, width, PromptDepthAnythingPreprocessConfig{});
        std::copy(values.begin(), values.end(), output); return 0;
    } catch (...) { return 1; }
}
extern "C" int postprocess(const float* source, int sh, int sw, int th, int tw, float* output) {
    try {
        auto values = resize_prompt_depth(source, sh, sw, th, tw);
        std::copy(values.begin(), values.end(), output); return 0;
    } catch (...) { return 1; }
}
""")
    library = temp / "processor.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            str(root),
            str(bridge),
            str(root / "families/prompt_depth_anything/runtime/image_preprocess.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    module = ctypes.CDLL(str(library))
    module.preprocess.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    module.postprocess.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    return module


@pytest.mark.parametrize("side", [1, 73, 756, 913])
def test_pillow_bicubic_and_imagenet_normalization(native_processor, side):
    from PIL import Image
    from transformers import PromptDepthAnythingImageProcessor

    pixels = np.random.default_rng(451).integers(0, 256, (side, side, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 756, 756), dtype=np.float32)
    assert native_processor.preprocess(source.ctypes.data, side, side, output.ctypes.data) == 0
    processor = PromptDepthAnythingImageProcessor(
        size=dict(height=756, width=756),
        keep_aspect_ratio=True,
        ensure_multiple_of=14,
        resample=3,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    expected = processor(
        images=Image.fromarray(pixels), return_tensors="np", input_data_format="channels_last"
    )["pixel_values"][0]
    np.testing.assert_allclose(output, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "shape", [(13, 17, 29, 31), (29, 31, 13, 17), (1, 1, 5, 7), (11, 13, 11, 13)]
)
def test_bicubic_depth_projection_matches_torch(native_processor, shape):
    import torch

    sh, sw, th, tw = shape
    source = np.random.default_rng(451).random((sh, sw), dtype=np.float32)
    output = np.empty((th, tw), dtype=np.float32)
    assert native_processor.postprocess(source.ctypes.data, sh, sw, th, tw, output.ctypes.data) == 0
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(source)[None, None], size=(th, tw), mode="bicubic", align_corners=False
    ).numpy()[0, 0]
    np.testing.assert_allclose(output, expected, atol=3e-6, rtol=0)


def test_non_square_empty_and_nonfinite_sources_are_rejected(native_processor):
    source = np.zeros((3, 4, 3), dtype=np.float32)
    output = np.empty((3, 756, 756), dtype=np.float32)
    assert native_processor.preprocess(source.ctypes.data, 3, 4, output.ctypes.data) == 1
    assert native_processor.preprocess(None, 0, 0, output.ctypes.data) == 1
    source[0, 0, 0] = np.nan
    assert native_processor.preprocess(source.ctypes.data, 3, 3, output.ctypes.data) == 1
