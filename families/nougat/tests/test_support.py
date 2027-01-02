# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from families.nougat.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.fixture
def config():
    return {
        "model_type": "vision-encoder-decoder",
        "architectures": ["VisionEncoderDecoderModel"],
        "encoder": {
            "model_type": "donut-swin",
            "image_size": [896, 672],
            "depths": [2, 2, 14, 2],
            "embed_dim": 128,
        },
        "decoder": {
            "model_type": "mbart",
            "vocab_size": 50_000,
            "d_model": 1024,
            "decoder_layers": 10,
        },
    }


def test_nougat_base_resolution(config):
    result = describe(ModelMetadata(config, {}))
    assert result is not None
    assert result.tasks == ("images_text_to_text",)
    assert result.default_task == "images_text_to_text"
    assert result.default_precision == "fp16"
    assert {variant.precision for variant in result.variants} == {"fp16", "fp32"}


@pytest.mark.parametrize(
    ("section", "key", "replacement"),
    [
        (None, "architectures", ["TrOCRForCausalLM"]),
        (None, "encoder", None),
        ("encoder", "model_type", "vit"),
        ("encoder", "image_size", [2560, 1920]),
        ("encoder", "depths", [2, 2, 6, 2]),
        ("encoder", "embed_dim", 128.0),
        ("decoder", "model_type", "trocr"),
        ("decoder", "vocab_size", 57525),
        ("decoder", "decoder_layers", 4),
    ],
)
def test_other_graphs_are_not_claimed(config, section, key, replacement):
    changed = copy.deepcopy(config)
    target = changed if section is None else changed[section]
    target[key] = replacement
    assert describe(ModelMetadata(changed, {})) is None


@pytest.mark.parametrize("bad_size", [[896.0, 672], [896, 672.0]])
def test_rejects_wrong_types_inside_the_image_size(config, bad_size):
    config["encoder"]["image_size"] = bad_size
    assert describe(ModelMetadata(config, {})) is None


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_build_rejects_other_precisions_before_loading(precision):
    from types import SimpleNamespace

    from families.nougat.model import build

    request = SimpleNamespace(task="images_text_to_text", backend="trt", precision=precision)
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, None)
