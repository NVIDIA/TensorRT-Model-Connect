# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from families.imagegpt.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "imagegpt",
        "activation_function": "quick_gelu",
        "n_embd": 512,
        "n_head": 8,
        "n_layer": 24,
        "n_positions": 1024,
        "vocab_size": 513,
        "layer_norm_epsilon": 1e-5,
    }
    processor = {"size": 32, "resample": 2, "clusters": np.zeros((512, 3)).tolist()}
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_processor_preserves_complete_pixel_grid_and_color_palette(tmp_path):
    _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["image_size"] == 32 and runtime["hidden_size"] == 512
    assert np.asarray(runtime["clusters"]).shape == (512, 3)


@pytest.mark.parametrize(
    "changes",
    [
        {"activation_function": "gelu"},
        {"add_cross_attention": True},
        {"reorder_and_upcast_attn": True},
        {"n_head": 7},
        {"n_inner": 0},
        {"layer_norm_epsilon": 0},
    ],
)
def test_changed_topology_is_rejected(tmp_path, changes):
    cfg, _ = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [{"size": 64}, {"resample": 3}, {"do_color_quantize": False}, {"clusters": [[0, 0, 0]]}],
)
def test_changed_preprocessing_is_rejected(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_class_scores"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "imagegpt", "image_to_token_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_native_color_quantizer_matches_pillow_and_reference_distance(tmp_path):
    from PIL import Image
    from transformers import ImageGPTImageProcessor

    repo = Path(__file__).resolve().parents[3]
    wrapper = tmp_path / "quantize.cpp"
    wrapper.write_text("""#include "families/imagegpt/runtime/image_preprocess.h"
#include <algorithm>
extern "C" int quantize(const float* pixels, int h, int w, const double* palette, int count, int* ids) {
    trtmc::ImagegptPreprocessConfig config;
    for (int i = 0; i < count; ++i) config.clusters.push_back({palette[3*i], palette[3*i+1], palette[3*i+2]});
    const auto output = trtmc::preprocess_imagegpt_image(pixels, h, w, config);
    std::copy(output.begin(), output.end(), ids);
    return static_cast<int>(output.size());
}
""")
    library = tmp_path / "quantize.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            "-I",
            str(repo),
            str(wrapper),
            str(repo / "families/imagegpt/runtime/image_preprocess.cpp"),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
    )
    function = ctypes.CDLL(str(library)).quantize
    function.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    function.restype = ctypes.c_int
    rng = np.random.default_rng(509)
    palette = rng.uniform(-1, 1, (512, 3))
    palette[1] = palette[0]  # Exact ties retain the first vocabulary ID.
    processor = ImageGPTImageProcessor(clusters=palette, size={"height": 32, "width": 32})
    for height, width in ((73, 91), (17, 29), (32, 32)):
        pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        source = pixels.astype(np.float32) / 255
        actual = np.empty(1024, dtype=np.int32)
        assert (
            function(
                source.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                height,
                width,
                palette.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                512,
                actual.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            == 1024
        )
        expected = processor(images=Image.fromarray(pixels))["input_ids"][0]
        np.testing.assert_array_equal(actual, expected)
