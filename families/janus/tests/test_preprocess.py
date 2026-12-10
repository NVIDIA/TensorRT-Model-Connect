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
    temp = tmp_path_factory.mktemp("janus-preprocess")
    bridge = temp / "bridge.cpp"
    bridge.write_text("""
#include "families/janus/runtime/image_preprocess.h"
#include <algorithm>
#include <stdexcept>
extern "C" int preprocess(const float* input, int height, int width, float* output, int* geometry) {
    try {
        trtmc::janus::JanusPreprocessConfig config;
        const auto shape = trtmc::janus::compute_janus_resize_shape(height, width, config);
        const auto pixels = trtmc::janus::preprocess_janus_image(input, height, width, config);
        std::copy(pixels.begin(), pixels.end(), output);
        geometry[0] = shape.height; geometry[1] = shape.width;
        geometry[2] = shape.pad_top; geometry[3] = shape.pad_left;
        return 0;
    } catch (...) { return 1; }
}
extern "C" int check_resize_shape(int height, int width) {
    try {
        (void)trtmc::janus::compute_janus_resize_shape(height, width, {});
        return 0;
    } catch (const std::invalid_argument&) { return 1; }
}
""")
    library = temp / "preprocess.so"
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
            str(root / "families/janus/runtime/image_preprocess.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    bindings = ctypes.CDLL(str(library))
    bindings.preprocess.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    bindings.preprocess.restype = ctypes.c_int
    bindings.check_resize_shape.argtypes = [ctypes.c_int, ctypes.c_int]
    bindings.check_resize_shape.restype = ctypes.c_int
    return bindings


@pytest.mark.parametrize("shape", [(73, 91), (91, 73), (384, 384), (23, 256), (1, 1024)])
def test_native_resize_rounding_padding_and_normalization_match_pillow(native_preprocess, shape):
    from PIL import Image
    from transformers import JanusImageProcessor

    pixels = np.random.default_rng(469).integers(0, 256, (*shape, 3), dtype=np.uint8)
    source = np.ascontiguousarray(pixels.astype(np.float32) / 255)
    output = np.empty((3, 384, 384), dtype=np.float32)
    geometry = np.empty(4, dtype=np.int32)
    assert (
        native_preprocess.preprocess(source.ctypes.data, *shape, output.ctypes.data, geometry.ctypes.data) == 0
    )
    processor = JanusImageProcessor(
        size=dict(height=384, width=384), min_size=14, image_mean=[0.5] * 3, image_std=[0.5] * 3
    )
    expected = processor(
        images=Image.fromarray(pixels), return_tensors="np", input_data_format="channels_last"
    )["pixel_values"][0]
    np.testing.assert_allclose(output, expected, atol=2e-7, rtol=0)
    resized = tuple(max(round(side * (384 / max(shape))), 14) for side in shape)
    assert geometry.tolist() == [*resized, (384 - resized[0]) // 2, (384 - resized[1]) // 2]


def test_resize_bounds_source_and_intermediate_work(native_preprocess):
    assert native_preprocess.check_resize_shape(4320, 7680) == 0
    assert native_preprocess.check_resize_shape(8192, 8192) == 1
    assert native_preprocess.check_resize_shape(2_500_000, 1) == 1
