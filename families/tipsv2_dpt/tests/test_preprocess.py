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
    temp = tmp_path_factory.mktemp("tipsv2_dpt-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/tipsv2_dpt/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int preprocess(const float* input, int h, int w, float* output) {
    try {
        auto values = trtmc::tipsv2_dpt::preprocess_tipsv2_dpt_image(input, h, w, trtmc::tipsv2_dpt::Tipsv2DptPreprocessConfig{});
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
            str(root / "families/tipsv2_dpt/runtime/image_preprocess.cpp"),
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
    from torchvision import transforms

    pixels = np.random.default_rng(503).integers(0, 256, (448, 448, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 448, 448), np.float32)
    assert native_preprocess(source.ctypes.data, 448, 448, output.ctypes.data) == 0
    # The pinned upstream DPT model card specifies Resize((448,448)) + ToTensor.
    expected = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor()])(
        Image.fromarray(pixels)
    ).numpy()
    np.testing.assert_array_equal(output, expected)


def test_other_source_sizes_and_nonfinite_pixels_are_rejected(native_preprocess):
    source = np.zeros((448, 448, 3), np.float32)
    output = np.empty((3, 448, 448), np.float32)
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 1
    assert native_preprocess(source.ctypes.data, 448, 447, output.ctypes.data) == 1
    assert native_preprocess(None, 448, 448, output.ctypes.data) == 1
    source[0, 0, 0] = np.nan
    assert native_preprocess(source.ctypes.data, 448, 448, output.ctypes.data) == 1
