# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for SANA-Video model discovery and fixed bundle geometry."""

import json

import pytest

from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

from families.sana_video.model import _geometry


def test_sana_video_diffusers_metadata_selects_text_to_video(tmp_path):
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "SanaVideoPipeline"}), encoding="utf-8"
    )
    owner, support = resolve_family(load_model_metadata(tmp_path))
    assert owner == "sana_video"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "bf16"
    assert {(variant.precision, variant.quantization) for variant in support.variants} >= {
        ("bf16", None),
        ("fp32", None),
        ("bf16", "fp8"),
    }


@pytest.mark.parametrize("precision", ["fp16"])
def test_sana_video_rejects_other_denoiser_precisions(tmp_path, precision):
    from tensorrt_model_connect import BuildRequest

    from families.sana_video.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="sana_video",
        task="text_to_video",
        precision=precision,
    )
    with pytest.raises(ValueError, match="bf16 or fp32"):
        build(request, writer=None)


@pytest.mark.parametrize(
    "height,width,frames", [(481, 832, 81), (832, 832, 81), (480, 832, 80), (480, 832, 125)]
)
def test_sana_video_invalid_geometry_fails_before_loading_weights(height, width, frames):
    with pytest.raises(ValueError, match="SANA-Video"):
        _geometry(height, width, frames)


def test_sana_video_defaults_match_diffusers_480p():
    assert _geometry(None, None, None) == (480, 832, 81)


@pytest.mark.parametrize(
    "mean,std",
    [(1e50, 1.0), (0.0, 1e50), (0.0, 1e-50), (0.0, 1e-39)],
)
def test_vae_rejects_unrepresentable_float32_normalization(mean, std):
    from families.sana_video.model import _validate_latent_normalization

    with pytest.raises(ValueError, match="FP32"):
        _validate_latent_normalization({"latents_mean": [mean] * 16, "latents_std": [std] * 16})


def test_vae_accepts_ordinary_float32_normalization():
    from families.sana_video.model import _validate_latent_normalization

    _validate_latent_normalization({"latents_mean": [0.0] * 16, "latents_std": [1.0] * 16})


@pytest.mark.parametrize(
    "group,field,value",
    [
        ("model", "dropout", 0.5),
        ("model", "fuse_unk", False),
        ("pre_tokenizer", "behavior", "Removed"),
        ("post_processor", "single", []),
        (
            "post_processor",
            "single",
            [
                {"SpecialToken": {"id": "<bos>", "type_id": 0.0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
        ),
        ("added", "normalized", True),
        ("added", "id", 2.0),
        ("model", "vocab", {"<pad>": 0, "<bos>": 2, "<unk>": 3, "a": 3}),
    ],
)
def test_tokenizer_rejects_unimplemented_preprocessing(tmp_path, group, field, value):
    from families.sana_video.model import _validate_tokenizer

    added = {
        "content": "<bos>",
        "id": 2,
        "lstrip": False,
        "rstrip": False,
        "single_word": False,
        "normalized": False,
    }
    data = {
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": True,
            "ignore_merges": False,
            "dropout": None,
            "fuse_unk": True,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "vocab": {"<pad>": 0, "<unused>": 1, "<bos>": 2, "<unk>": 3},
        },
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "special_tokens": {"<bos>": {"ids": [2]}},
        },
        "added_tokens": [added],
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    _validate_tokenizer(path, 4)
    target = added if group == "added" else data[group]
    target[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    error = "vocabulary" if field == "vocab" else field
    with pytest.raises(ValueError, match=error):
        _validate_tokenizer(path, 4)
