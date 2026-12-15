# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def native_preprocess(tmp_path_factory):
    work = tmp_path_factory.mktemp("slanext-preprocess")
    bridge = work / "bridge.cpp"
    bridge.write_text("""
#include "families/slanext/runtime/image.h"
#include <algorithm>
extern "C" int prepare(const void* data, unsigned height, unsigned width,
                        unsigned long bytes, bool fp32, float* output) {
    using namespace trtmc::internal;
    try {
        const auto format = fp32 ? ImageFormat::Float32 : ImageFormat::UInt8;
        const auto image = ImageView{data, bytes, height, width, 3, format};
        const auto result = trtmc::slanext::preprocess(image);
        std::copy(result.begin(), result.end(), output);
        return 0;
    } catch (...) {
        return 1;
    }
}
""")
    library = work / "processor.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            "-I",
            str(ROOT),
            "-I",
            str(ROOT / "core/runtime/include"),
            str(bridge),
            str(ROOT / "families/slanext/runtime/image.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    function = ctypes.CDLL(str(library)).prepare
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.c_bool,
        ctypes.c_void_p,
    ]
    return function


@pytest.mark.parametrize(
    "height,width,target_h,target_w",
    [(512, 512, 512, 512), (331, 594, 285, 512), (520, 371, 512, 365), (512, 256, 512, 256)],
)
def test_reference_resize_and_padding(native_preprocess, height, width, target_h, target_w):
    values = (np.arange(height * width * 3, dtype=np.uint32) * 37) % 251
    source = values.astype(np.uint8).reshape(height, width, 3)
    output = np.empty((3, 512, 512), np.float32)
    assert (
        native_preprocess(
            source.ctypes.data, height, width, source.nbytes, False, output.ctypes.data
        )
        == 0
    )
    # Packed resized bytes from SLANeXtImageProcessor in Transformers 5.16.1.
    with np.load(Path(__file__).parent / "references/processor.npz", allow_pickle=False) as saved:
        pixels = saved[f"h{height}_w{width}"]
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None] * np.float32(255)
    std = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None] * np.float32(255)
    np.testing.assert_array_equal(output[:, :target_h, :target_w], (pixels - mean) / std)
    np.testing.assert_array_equal(output[:, target_h:, :], 0)
    np.testing.assert_array_equal(output[:, :, target_w:], 0)


def test_unit_axis_and_invalid_float_image(native_preprocess):
    source = np.full((1, 2, 3), 1, dtype=np.float32)
    output = np.empty((3, 512, 512), np.float32)
    args = source.ctypes.data, 1, 2, source.nbytes, True, output.ctypes.data
    assert native_preprocess(*args) == 0
    expected = (1 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(output[:, 255, 511], expected, atol=5e-7, rtol=0)
    np.testing.assert_array_equal(output[:, 256:], 0)
    source[0, 0, 0] = np.nan
    assert native_preprocess(*args) == 1
