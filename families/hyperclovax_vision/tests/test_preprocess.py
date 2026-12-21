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
    temp = tmp_path_factory.mktemp("hyperclovax_vision-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/hyperclovax_vision/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int preprocess(const float* input, int h, int w, float* output) {
    try {
        auto values = trtmc::hyperclovax_vision::preprocess_hyperclovax_vision_image(input, h, w, trtmc::hyperclovax_vision::HyperClovaXVisionPreprocessConfig{});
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
            str(root / "families/hyperclovax_vision/runtime/image_preprocess.cpp"),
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
    from transformers import Qwen2VLImageProcessor

    pixels = np.random.default_rng(445).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 224, 224), np.float32)
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 0
    processor = Qwen2VLImageProcessor(
        min_pixels=3136, max_pixels=2073600, patch_size=14, temporal_patch_size=2, merge_size=2
    )
    inputs = processor(images=Image.fromarray(pixels), return_tensors="pt")
    # Independently undo the public processor's 2x2 and temporal packing.
    packed = inputs["pixel_values"].numpy().reshape(8, 8, 2, 2, 3, 2, 14, 14)
    image = packed[:, :, :, :, :, 0].transpose(4, 0, 2, 5, 1, 3, 6).reshape(3, 224, 224)
    np.testing.assert_allclose(output, image, atol=5e-7, rtol=0)


def test_other_source_sizes_and_nonfinite_pixels_are_rejected(native_preprocess):
    source = np.zeros((224, 224, 3), np.float32)
    output = np.empty((3, 224, 224), np.float32)
    assert native_preprocess(source.ctypes.data, 112, 112, output.ctypes.data) == 1
    assert native_preprocess(source.ctypes.data, 224, 447, output.ctypes.data) == 1
    assert native_preprocess(None, 224, 224, output.ctypes.data) == 1
    source[0, 0, 0] = np.nan
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 1
