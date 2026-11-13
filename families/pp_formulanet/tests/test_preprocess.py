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
    temp = tmp_path_factory.mktemp("pp_formulanet-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/pp_formulanet/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int preprocess(const float* input, int h, int w, float* output) {
    try {
        auto values = trtmc::pp_formulanet::preprocess_pp_formulanet_image(input, h, w, trtmc::pp_formulanet::PPFormulaNetPreprocessConfig{});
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
            str(root / "families/pp_formulanet/runtime/image_preprocess.cpp"),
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
    from transformers import PPFormulaNetImageProcessor

    pixels = np.random.default_rng(555).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 768, 768), np.float32)
    assert native_preprocess(source.ctypes.data, 768, 768, output.ctypes.data) == 0
    processor = PPFormulaNetImageProcessor(
        size=dict(height=768, width=768),
        resample=2,
        image_mean=[0.7931, 0.7931, 0.7931],
        image_std=[0.1738, 0.1738, 0.1738],
    )
    inputs = processor(images=Image.fromarray(pixels), return_tensors="pt")
    np.testing.assert_allclose(output, inputs["pixel_values"].numpy()[0], atol=5e-7, rtol=0)


def test_other_source_sizes_and_nonfinite_pixels_are_rejected(native_preprocess):
    source = np.zeros((768, 768, 3), np.float32)
    output = np.empty((3, 768, 768), np.float32)
    assert native_preprocess(source.ctypes.data, 224, 224, output.ctypes.data) == 1
    assert native_preprocess(source.ctypes.data, 768, 447, output.ctypes.data) == 1
    assert native_preprocess(None, 768, 768, output.ctypes.data) == 1
    source[0, 0, 0] = np.nan
    assert native_preprocess(source.ctypes.data, 768, 768, output.ctypes.data) == 1


def test_images_requiring_margin_crop_are_rejected(native_preprocess):
    from PIL import Image
    from transformers import PPFormulaNetImageProcessor

    pixels = np.full((768, 768, 3), 255, dtype=np.uint8)
    pixels[200:500, 200:500] = 0
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 768, 768), np.float32)
    assert native_preprocess(source.ctypes.data, 768, 768, output.ctypes.data) == 1
    processor = PPFormulaNetImageProcessor()
    cropped = processor.crop_margin(
        __import__("torch").from_numpy(np.asarray(Image.fromarray(pixels)).copy()).permute(2, 0, 1)
    )
    assert tuple(cropped.shape[-2:]) == (300, 300)
