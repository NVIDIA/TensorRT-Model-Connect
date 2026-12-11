# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU build-side unit tests for OmDet-Turbo config, request contract, tokenizer, and geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from families.omdet_turbo import config as config_module
from families.omdet_turbo import graph as graph_module
from families.omdet_turbo import model as model_module
from families.omdet_turbo import tokenizer as tokenizer_module

_BASE_CONFIG = {
    "model_type": "omdet-turbo",
    "architectures": ["OmDetTurboForObjectDetection"],
    "use_timm_backbone": True,
    "apply_layernorm_after_vision_backbone": True,
    "backbone_depths": [2, 2, 6, 2],
    "backbone_num_heads": [3, 6, 12, 24],
    "backbone_embed_dim": 96,
    "backbone_window_size": 7,
    "backbone_out_indices": [1, 2, 3],
    "backbone_kwargs": {"always_partition": True, "img_size": 640, "out_indices": [1, 2, 3]},
    "encoder_in_channels": [192, 384, 768],
    "vision_features_channels": [256, 256, 256],
    "d_model": 256,
    "decoder_hidden_dim": 256,
    "num_feature_levels": 3,
    "encoder_layers": 1,
    "encoder_attention_heads": 8,
    "encoder_dim_feedforward": 2048,
    "encoder_projection_indices": [2],
    "hidden_expansion": 1,
    "conv_norm_activation": "gelu",
    "csp_activation": "silu",
    "encoder_feedforward_activation": "relu",
    "decoder_activation": "relu",
    "decoder_num_layers": 6,
    "decoder_num_heads": 8,
    "decoder_dim_feedforward": 2048,
    "decoder_num_points": 4,
    "num_queries": 900,
    "class_embed_dim": 512,
    "class_distance_type": "cosine",
    "task_encoder_hidden_dim": 1024,
    "text_projection_in_dim": 512,
    "text_projection_out_dim": 512,
    "layer_norm_eps": 1e-5,
    "batch_norm_eps": 1e-5,
    "positional_encoding_temperature": 10000,
    "learn_initial_query": False,
    "eval_size": None,
    "text_config": {"model_type": "clip_text_model"},
}

_BASE_PREPROCESSOR = {
    "do_normalize": True,
    "do_pad": False,
    "do_rescale": False,
    "do_resize": True,
    "resample": 2,
    "rescale_factor": 1.0 / 255.0,
    "image_mean": [123.675, 116.28, 103.53],
    "image_std": [58.395, 57.12, 57.375],
    "size": {"height": 640, "width": 640},
}


def _make_model_dir(tmp_path: Path, *, cfg_overrides: dict | None = None, pre_overrides: dict | None = None) -> Path:
    cfg = json.loads(json.dumps(_BASE_CONFIG))
    if cfg_overrides:
        cfg.update(cfg_overrides)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    pre = json.loads(json.dumps(_BASE_PREPROCESSOR))
    if pre_overrides:
        pre.update(pre_overrides)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    return tmp_path


class _DummyRequest:
    def __init__(self, **kwargs):
        self.model_dir = kwargs.pop("model_dir", ".")
        self.task = kwargs.pop("task", "image_text_to_boxes")
        self.backend = kwargs.pop("backend", "trt")
        self.precision = kwargs.pop("precision", "fp32")
        self.dynamic_kv_cache = False
        self.max_batch_size = 1
        self.tensor_parallel_size = 1
        self.context_parallel_size = 1
        self.video_num_frames = None
        self.max_sequence_length = None
        self.quantization = None
        self.fp32_layers = ()
        self.mtp_seq_len = None
        self.max_prefill_tokens = None
        self.image_height = 640
        self.image_width = 640
        self.verbose = False
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_resolve_valid_config(tmp_path: Path) -> None:
    cfg = config_module.resolve(_make_model_dir(tmp_path), image_size=640)
    assert cfg["shapes"] == [(80, 80), (40, 40), (20, 20)]
    assert cfg["pixel_scale"] == pytest.approx(255.0)
    assert cfg["text"]["vocab_size"] == 49408
    assert cfg["text"]["max_position_embeddings"] == 77


def test_resolve_do_rescale_true(tmp_path: Path) -> None:
    cfg = config_module.resolve(
        _make_model_dir(
            tmp_path,
            pre_overrides={
                "do_rescale": True,
                "rescale_factor": 1.0 / 255.0,
                "image_mean": [0.485, 0.456, 0.406],
                "image_std": [0.229, 0.224, 0.225],
            },
        ),
        image_size=640,
    )
    assert cfg["pixel_scale"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("cfg_overrides", "pre_overrides", "error"),
    [
        ({"use_timm_backbone": False}, None, NotImplementedError),
        ({"learn_initial_query": True}, None, NotImplementedError),
        ({"eval_size": [640, 640]}, None, NotImplementedError),
        ({"hidden_expansion": 2}, None, NotImplementedError),
        ({"conv_norm_activation": "silu"}, None, NotImplementedError),
        ({"csp_activation": "relu"}, None, NotImplementedError),
        ({"text_config": {"model_type": "bert"}}, None, NotImplementedError),
        ({"num_queries": 900.0}, None, ValueError),
        ({"num_queries": 3841}, None, ValueError),
        ({"class_embed_dim": 768, "text_projection_out_dim": 768}, None, ValueError),
        ({"layer_norm_eps": 1e-50}, None, ValueError),
        ({"batch_norm_eps": 1e-50}, None, ValueError),
        ({"text_config": {"model_type": "clip_text_model", "layer_norm_eps": 1e-50}}, None, ValueError),
        ({"d_model": True}, None, ValueError),
        ({"class_distance_type": "l2"}, None, ValueError),
        ({"image_size": 320}, None, ValueError),
        ({"backbone_image_size": 320}, None, ValueError),
        ({"backbone_kwargs": {"always_partition": True, "img_size": 320, "out_indices": [1, 2, 3]}}, None, ValueError),
        ({"text_config": {"model_type": "clip_text_model", "max_position_embeddings": 4097}}, None, ValueError),
        ({"text_config": {"model_type": "clip_text_model", "vocab_size": (1 << 20) + 1}}, None, ValueError),
        (None, {"do_pad": True}, NotImplementedError),
        (None, {"do_normalize": False}, NotImplementedError),
        (None, {"resample": 3}, NotImplementedError),
        (None, {"size": {"height": 320, "width": 320}}, ValueError),
        (None, {"image_std": [1e-45, 57.12, 57.375]}, ValueError),
        (None, {"image_std": [0.0, 57.12, 57.375]}, ValueError),
    ],
)
def test_resolve_rejects_invalid_configs(
    tmp_path: Path, cfg_overrides: dict | None, pre_overrides: dict | None, error: type[Exception]
) -> None:
    with pytest.raises(error):
        config_module.resolve(
            _make_model_dir(tmp_path, cfg_overrides=cfg_overrides, pre_overrides=pre_overrides),
            image_size=640,
        )


def test_resolve_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "omdet-turbo", "model_type": "omdet-turbo"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        config_module.resolve(tmp_path, image_size=640)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"task": "object_detection"}, ValueError),
        ({"backend": "trt_rtx"}, ValueError),
        ({"precision": "fp16"}, ValueError),
        ({"precision": "bf16"}, ValueError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"video_num_frames": 4}, NotImplementedError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"mtp_seq_len": 2}, NotImplementedError),
        ({"image_height": 640, "image_width": 512}, NotImplementedError),
        ({"image_height": 640.5, "image_width": 640}, ValueError),
        ({"image_height": 0, "image_width": 0}, ValueError),
        ({"image_height": 650, "image_width": 650}, ValueError),
        ({"image_height": 64, "image_width": 64}, ValueError),
        ({"max_sequence_length": 77.5}, ValueError),
        ({"max_sequence_length": 64}, NotImplementedError),
    ],
)
def test_build_rejects_unsupported_requests(tmp_path: Path, overrides: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        model_module.build(_DummyRequest(model_dir=_make_model_dir(tmp_path), **overrides), writer=None)


def test_geometry_helpers_match_reference_formulas() -> None:
    pos = graph_module.sine_position_embedding(4, 3, embed_dim=8, temperature=10000.0)
    assert pos.shape == (1, 12, 8)
    assert np.isfinite(pos).all()
    # indexing="ij" over (grid_w, grid_h) puts w=0, h=1 at index 1 (sin_w=0, cos_w=1, sin_h=sin(1)).
    np.testing.assert_allclose(pos[0, 1, 0], 0.0, atol=1e-7)
    np.testing.assert_allclose(pos[0, 1, 2], 1.0, atol=1e-7)
    np.testing.assert_allclose(pos[0, 1, 4], np.sin(1.0), atol=1e-6)

    rel = graph_module.relative_position_index(7)
    assert rel.shape == (49, 49)
    assert int(rel.min()) == 0 and int(rel.max()) == 168

    mask = graph_module.shifted_window_mask(14, 14, 7, 3)
    assert mask.shape == (4, 49, 49)
    # Top-left window (index 0) is entirely inside region 0, so it has no masked entries.
    assert np.all(mask[0] == 0.0)
    assert np.any(mask[3] == -100.0)


def test_build_clip_tokenizer_json_validates_and_serializes(tmp_path: Path) -> None:
    symbols = tokenizer_module._byte_encoder_symbols()
    vocab: dict[str, int] = {}
    for s in symbols:
        vocab[s] = len(vocab)
        vocab[s + "</w>"] = len(vocab)
    vocab["ca"] = len(vocab)
    vocab["car</w>"] = len(vocab)
    vocab[tokenizer_module.BOS_TOKEN] = len(vocab)
    vocab[tokenizer_module.EOS_TOKEN] = len(vocab)

    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\nc a\nca r</w>\n", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "bos_token": "<|startoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "unk_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )

    payload = json.loads(
        tokenizer_module.build_clip_tokenizer_json(
            tmp_path, expected_vocab_size=len(vocab), expected_max_length=77
        ).decode("utf-8")
    )
    assert payload["version"] == "1.0"
    assert payload["merges"] == ["c a", "ca r</w>"]
    assert payload["bos_token_id"] == vocab[tokenizer_module.BOS_TOKEN]
    assert payload["eos_token_id"] == vocab[tokenizer_module.EOS_TOKEN]

    # Duplicate merge must be rejected.
    (tmp_path / "merges.txt").write_text("#version: 0.2\nc a\nc a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate BPE merge"):
        tokenizer_module.build_clip_tokenizer_json(
            tmp_path, expected_vocab_size=len(vocab), expected_max_length=77
        )

    # Runtime length/vocab bounds must be enforced at build time.
    with pytest.raises(ValueError, match="max_length"):
        tokenizer_module.build_clip_tokenizer_json(
            tmp_path, expected_vocab_size=len(vocab), expected_max_length=4097
        )
    with pytest.raises(ValueError, match="vocab_size"):
        tokenizer_module.build_clip_tokenizer_json(
            tmp_path, expected_vocab_size=(1 << 20) + 1, expected_max_length=77
        )

    # Mismatched request image_size vs default (640) must fail even when size keys are omitted.
    minimal_dir = tmp_path / "omitted_size"
    minimal_dir.mkdir()
    minimal_cfg = json.loads(json.dumps(_BASE_CONFIG))
    minimal_cfg.pop("backbone_kwargs", None)
    (minimal_dir / "config.json").write_text(json.dumps(minimal_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="image_size"):
        config_module.resolve(minimal_dir, image_size=320)

    # Mismatched request image_size vs checkpoint backbone_kwargs.img_size must fail.
    with pytest.raises(ValueError, match="image_size"):
        config_module.resolve(_make_model_dir(tmp_path), image_size=320)

    # Oversized vocabulary token (> 16384 UTF-8 bytes) must be rejected before engine build.
    bad_vocab = dict(vocab)
    bad_vocab["x" * (config_module.MAX_VOCAB_TOKEN_BYTES + 1)] = len(bad_vocab)
    (tmp_path / "vocab.json").write_text(json.dumps(bad_vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\nc a\nca r</w>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="oversized token"):
        tokenizer_module.build_clip_tokenizer_json(
            tmp_path, expected_vocab_size=len(bad_vocab), expected_max_length=77
        )


def test_compare_detections_matches_by_label_before_iou() -> None:
    from families.omdet_turbo.tests.test_e2e import _compare_detections

    box = [10.0, 20.0, 110.0, 120.0]
    actual = {
        "image_height": 200,
        "image_width": 200,
        "box_format": "xyxy",
        "coordinate_space": "original_image_pixels",
        "parse_complete": True,
        "labels": ["sky", "car"],
        "scores": [0.80, 0.79],
        "boxes": [*box, *box],
    }
    expected = [
        {"label": "car", "score": 0.80, "box": box},
        {"label": "sky", "score": 0.79, "box": box},
    ]
    _, worst_iou, worst_score, matching_labels = _compare_detections(actual, expected)
    assert worst_iou == pytest.approx(1.0)
    assert worst_score == pytest.approx(0.01)
    assert matching_labels == 2

    # Missing or mismatched label must still fail.
    wrong_label = [
        {"label": "car", "score": 0.80, "box": box},
        {"label": "ocean", "score": 0.79, "box": box},
    ]
    with pytest.raises(AssertionError, match="no same-label reference match"):
        _compare_detections(actual, wrong_label)

    # Non-finite score or box coordinate must fail instead of being dropped by max().
    nan_actual = dict(actual, scores=[float("nan"), 0.79])
    with pytest.raises(AssertionError, match="non-finite score"):
        _compare_detections(nan_actual, expected)
    nan_ref = [{"label": "car", "score": float("nan"), "box": box}, {"label": "sky", "score": 0.79, "box": box}]
    with pytest.raises(AssertionError, match="non-finite score"):
        _compare_detections(actual, nan_ref)
