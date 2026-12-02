# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-side unit tests for mm_grounding_dino: config, request contract, prompt derivation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from families.mm_grounding_dino import config as config_module
from families.mm_grounding_dino import model as model_module
from families.mm_grounding_dino import text_builder

_MINIMAL = {
    "model_type": "mm-grounding-dino",
    "architectures": ["MMGroundingDinoForObjectDetection"],
    "two_stage": True,
    "embedding_init_target": True,
    "d_model": 256,
    "num_feature_levels": 5,
    "positional_embedding_temperature": 20,
    "decoder_bbox_embed_share": False,
    "backbone_config": {
        "model_type": "swin", "depths": [2, 2, 18, 2],
        "num_heads": [6, 12, 24, 48], "out_indices": [1, 2, 3, 4],
        "patch_size": 4, "window_size": 12,
    },
    "text_config": {"num_hidden_layers": 12, "num_attention_heads": 12},
    "num_queries": 900,
    "max_text_len": 256,
}


def _model_dir(tmp_path: Path, **overrides) -> Path:
    raw = json.loads(json.dumps(_MINIMAL))
    raw.update(overrides)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "overrides",
    [
        {"two_stage": False},
        {"embedding_init_target": False},
        {"position_embedding_type": "learned"},
        {"activation_function": "gelu"},
        {"backbone_config": {"model_type": "resnet"}},
    ],
)
def test_resolve_rejects_unsupported_checkpoints(tmp_path: Path, overrides: dict) -> None:
    with pytest.raises(NotImplementedError):
        config_module.resolve(_model_dir(tmp_path, **overrides), image_size=800)


class _Request:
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
        self.image_height = 800
        self.image_width = 800
        self.verbose = False
        for key, value in kwargs.items():
            setattr(self, key, value)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"task": "object_detection"}, ValueError),
        ({"backend": "onnx"}, ValueError),
        ({"backend": "trt_rtx"}, ValueError),
        ({"precision": "int8"}, ValueError),
        ({"precision": "fp16"}, ValueError),
        ({"precision": "bf16"}, ValueError),
        ({"max_batch_size": 4}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"video_num_frames": 8}, NotImplementedError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"fp32_layers": (1,)}, NotImplementedError),
        ({"mtp_seq_len": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"image_height": 800, "image_width": 1333}, NotImplementedError),
        ({"image_height": 801, "image_width": 801}, ValueError),
        ({"image_height": 64, "image_width": 64}, ValueError),
    ],
)
def test_build_rejects_unsupported_requests(tmp_path, overrides: dict, error: type) -> None:
    with pytest.raises(error):
        model_module.build(_Request(model_dir=_model_dir(tmp_path), **overrides), writer=None)


def test_phrase_structure_matches_the_reference() -> None:
    # [CLS] a cat . a remote control . [SEP]
    ids = [101, 1037, 4937, 1012, 1037, 6556, 2491, 1012, 102]
    block, positions = text_builder.block_masks_and_positions(ids)
    assert positions.tolist() == [0, 0, 1, 0, 0, 1, 2, 0, 0]
    # Inside a phrase, yes; across phrases, no; special tokens stand alone.
    assert block[1][2] and block[2][1]
    assert not block[1][5] and not block[5][1]
    assert block[0].tolist() == [True] + [False] * 8
    assert block[8].tolist() == [False] * 8 + [True]


def test_padding_is_masked_and_the_diagonal_survives() -> None:
    ids = [101, 1037, 4937, 1012, 102]
    block, _ = text_builder.block_masks_and_positions(ids)
    padded = np.zeros((8, 8), dtype=bool)
    padded[:5, :5] = block
    attention = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    additive = text_builder.self_attention_mask(padded, attention)
    assert additive.shape == (1, 8, 8)
    # A fully masked softmax row is NaN; every row keeps its own diagonal.
    assert np.all(np.diagonal(additive[0]) == 0.0)
    assert additive[0][0][5] < 0.0 and additive[0][5][0] < 0.0
    keys = text_builder.key_mask(attention)
    assert keys.shape == (1, 1, 8)
    assert np.all(keys[0, 0, :5] == 0.0) and np.all(keys[0, 0, 5:] < 0.0)


def test_decoder_uses_the_weight_set_for_each_layer(monkeypatch) -> None:
    from families.mm_grounding_dino import decoder_builder

    monkeypatch.setattr(decoder_builder.g, "add_linear", lambda _, x, weight, bias, dtype: x * weight + bias)
    config = {"decoder_bbox_embed_share": False, "box_head_layers": 1}
    weights = {
        "bbox_embed.0.layers.0.weight": 2.0,
        "bbox_embed.0.layers.0.bias": -1.0,
        "model.decoder.bbox_embed.5.layers.0.weight": 4.0,
        "model.decoder.bbox_embed.5.layers.0.bias": 0.5,
    }

    assert decoder_builder._box_delta(None, 3.0, weights, config, 0, np.float32) == 5.0
    assert decoder_builder._box_delta(None, 3.0, weights, config, 5, np.float32) == 12.5



@pytest.mark.parametrize("overrides", [
    {"decoder_bbox_embed_share": "false"},
    {"encoder_layers": 6.5},
    {"max_text_len": None},
    {"decoder_attention_heads": 4, "decoder_n_points": 8},
    {"decoder_cls_embed_share": 0},
])
def test_config_rejects_coerced_checkpoint_values(tmp_path, overrides):
    with pytest.raises(ValueError):
        config_module.resolve(_model_dir(tmp_path, **overrides), image_size=800)


@pytest.mark.parametrize("bad_std", [0.0, 1.0e-50, 1.0e39])
def test_preprocessor_rejects_unusable_standard_deviation(tmp_path, bad_std):
    checkpoint = _model_dir(tmp_path)
    (checkpoint / "preprocessor_config.json").write_text(
        json.dumps({"image_std": [1.0, bad_std, 1.0]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="image_std"):
        config_module.resolve(checkpoint, image_size=800)



def test_prompt_capacity_must_fit_framing_and_a_phrase(tmp_path):
    with pytest.raises(ValueError, match="max_text_len"):
        config_module.resolve(_model_dir(tmp_path, max_text_len=3), image_size=800)


def test_normalization_rejects_value_outside_fp32_before_rounding(tmp_path):
    checkpoint = _model_dir(tmp_path)
    (checkpoint / "preprocessor_config.json").write_text(
        json.dumps({"image_mean": [3.40282347e38, 0, 0], "image_std": [2, 2, 2]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="image_mean.*FP32 range"):
        config_module.resolve(checkpoint, image_size=800)



def test_checkpoint_override_evidence_marks_revision_unverified(tmp_path, monkeypatch):
    from families.mm_grounding_dino.tests.test_e2e import _model_dir

    monkeypatch.setenv("TRTMC_MM_GROUNDING_DINO_MODEL_DIR", str(tmp_path))
    directory, evidence = _model_dir({"hf_id": "example/model", "hf_revision": "pinned"})
    assert directory == tmp_path
    assert evidence == {"source": "local_override", "directory": str(tmp_path), "revision": "unverified"}



def test_duplicate_checkpoint_setting_is_rejected(tmp_path):
    checkpoint = _model_dir(tmp_path)
    path = checkpoint / "config.json"
    path.write_text(path.read_text().replace('{"model_type"', '{"max_text_len": 4, "model_type"'), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*max_text_len"):
        config_module.resolve(checkpoint, image_size=800)
