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
    temp = tmp_path_factory.mktemp("kosmos2_5-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/kosmos2_5/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int preprocess(const float* input, int h, int w, float* output) {
    try {
        auto values = trtmc::kosmos2_5::preprocess_kosmos2_5_image(input, h, w, trtmc::kosmos2_5::Kosmos2_5PreprocessConfig{});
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
            str(root / "families/kosmos2_5/runtime/image_preprocess.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    function = ctypes.CDLL(str(library)).preprocess
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return function


@pytest.mark.parametrize("uniform", [False, True])
def test_native_per_image_standardization_and_patch_binding(native_preprocess, uniform):
    from PIL import Image
    from transformers import Kosmos2_5ImageProcessor

    pixels = np.random.default_rng(511).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    if uniform:
        pixels[:] = 128
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 1024, 1024), np.float32)
    assert native_preprocess(source.ctypes.data, 1024, 1024, output.ctypes.data) == 0
    inputs = Kosmos2_5ImageProcessor()(images=Image.fromarray(pixels), return_tensors="pt")
    packed = inputs["flattened_patches"].numpy()[0]
    assert packed.shape == (4096, 770)
    np.testing.assert_array_equal(packed[:, 0], np.repeat(np.arange(1, 65), 64))
    np.testing.assert_array_equal(packed[:, 1], np.tile(np.arange(1, 65), 64))
    expected = (
        packed[:, 2:].reshape(64, 64, 16, 16, 3).transpose(4, 0, 2, 1, 3).reshape(3, 1024, 1024)
    )
    np.testing.assert_allclose(output, expected, atol=2e-6, rtol=0)
    assert inputs["attention_mask"].all()


def test_other_source_sizes_and_nonfinite_pixels_are_rejected(native_preprocess):
    source = np.zeros((1024, 1024, 3), np.float32)
    output = np.empty((3, 1024, 1024), np.float32)
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 1
    assert native_preprocess(source.ctypes.data, 1024, 447, output.ctypes.data) == 1
    assert native_preprocess(None, 1024, 1024, output.ctypes.data) == 1
    source[0, 0, 0] = np.nan
    assert native_preprocess(source.ctypes.data, 1024, 1024, output.ctypes.data) == 1
