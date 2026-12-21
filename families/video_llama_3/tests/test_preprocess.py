# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope="module")
def native_preprocess(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    temp = tmp_path_factory.mktemp("video_llama_3-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/video_llama_3/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int preprocess(const float* input, int h, int w, float* output) {
    try {
        auto values = trtmc::video_llama_3::preprocess_video_llama_3_image(input, h, w, trtmc::video_llama_3::VideoLlama3PreprocessConfig{});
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
            str(root / "families/video_llama_3/runtime/image_preprocess.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    function = ctypes.CDLL(str(library)).preprocess
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return function


def test_native_normalization_matches_complete_official_processor(native_preprocess):
    from PIL import Image
    from transformers import VideoLlama3ImageProcessor

    pixels = np.random.default_rng(461).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 224, 224), np.float32)
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 0
    processor = VideoLlama3ImageProcessor(
        size=dict(shortest_edge=3136, longest_edge=3211264),
        patch_size=14,
        temporal_patch_size=1,
        merge_size=1,
        resample=3,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    inputs = processor(images=Image.fromarray(pixels), return_tensors="pt")
    assert inputs["image_grid_thw"].tolist() == [[1, 16, 16]]
    assert inputs["image_merge_sizes"].tolist() == [1]
    # Undo the independent processor's patch packing to inspect the native CHW binding.
    expected = (
        inputs["pixel_values"]
        .numpy()
        .reshape(16, 16, 3, 14, 14)
        .transpose(2, 0, 3, 1, 4)
        .reshape(3, 224, 224)
    )
    np.testing.assert_allclose(output, expected, atol=2e-7, rtol=0)


def test_other_source_sizes_and_missing_pixels_are_rejected(native_preprocess):
    source = np.zeros((224, 224, 3), np.float32)
    output = np.empty((3, 224, 224), np.float32)
    assert native_preprocess(source.ctypes.data, 112, 112, output.ctypes.data) == 1
    assert native_preprocess(source.ctypes.data, 224, 223, output.ctypes.data) == 1
    assert native_preprocess(None, 224, 224, output.ctypes.data) == 1


def test_nonfinite_pixels_are_rejected_at_the_supported_size(native_preprocess):
    source = np.zeros((224, 224, 3), np.float32)
    output = np.empty((3, 224, 224), np.float32)
    source[0, 0, 0] = np.nan
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 1
