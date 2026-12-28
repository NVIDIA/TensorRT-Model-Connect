# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

from tensorrt_model_connect import BuildRequest
from families.pvt import model
from families.pvt.model import build, validate_config


def _config():
    return {
        "model_type": "pvt",
        "num_encoder_blocks": 4,
        "hidden_sizes": [64, 128, 320, 512],
        "depths": [2, 2, 2, 2],
        "num_attention_heads": [1, 2, 5, 8],
        "sequence_reduction_ratios": [8, 4, 2, 1],
        "patch_sizes": [4, 2, 2, 2],
        "strides": [4, 2, 2, 2],
        "mlp_ratios": [8, 8, 4, 4],
    }


def test_class_token_stage_retains_its_full_sequence():
    config = _config()
    assert validate_config(config)["layer_norm_eps"] == 1e-6
    assert validate_config({**config, "layer_norm_eps": 1e-5})["layer_norm_eps"] == 1e-5
    with pytest.raises(ValueError, match="class-token"):
        validate_config({**config, "sequence_reduction_ratios": [8,4,2,2]})


@pytest.fixture
def build_request(tmp_path):
    return BuildRequest(tmp_path, tmp_path / "out.bundle", "pvt", "image_to_class_scores", "fp32")


@pytest.mark.parametrize("task", ["classification", "embedding", "batch_image_to_class_scores"])
def test_reject_other_tasks_before_checkpoint_access(build_request, task):
    with pytest.raises(ValueError, match="task=image_to_class_scores"):
        build(replace(build_request, task=task), None)


@pytest.mark.parametrize("update", [
    {"precision": "fp16"}, {"precision": "bf16"}, {"backend": "trt_rtx"},
    {"tensor_parallel_size": 2}, {"context_parallel_size": 2}, {"max_batch_size": 2},
    {"max_sequence_length": 32}, {"dynamic_kv_cache": True}, {"quantization": "fp8"},
])
def test_unsupported_profiles_fail_before_checkpoint_access(build_request, update):
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(build_request, **update), None)


def test_reject_prefill_tokens(build_request):
    request = SimpleNamespace(**{**vars(build_request), "max_prefill_tokens": 64})
    with pytest.raises(NotImplementedError, match="max_prefill_tokens"):
        build(request, None)


@pytest.mark.parametrize("processor, expected_filter", [
    ({}, 3), ({"resample": 2}, 2), ({"resample": 3}, 3),
    ({"resample": 2.0}, 2), ({"resample": 3.0}, 3),
])
def test_bundle_preserves_checkpoint_metadata(build_request, monkeypatch, processor, expected_filter):
    root = build_request.model_dir
    # Classes can share a name, and JSON key order need not match score order.
    config = {**_config(), "id2label": {"1": "dog", "2": "crane", "0": "crane"}}
    (root / "config.json").write_text(json.dumps(config))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    save_file({"classifier.weight": np.zeros((3, 512), dtype=np.float32)},
              str(root / "model.safetensors"))
    monkeypatch.setattr(model, "compile_engine", lambda config, weights, verbose: b"plan")
    writer = Mock()
    build(build_request, writer)

    writer.set_header.assert_called_once_with(family="pvt", task="image_to_class_scores", backend="trt")
    writer.add_bytes.assert_called_once_with("classifier.plan", b"plan")
    writer.add_json.assert_called_once()
    section, runtime = writer.add_json.call_args.args
    assert section == "runtime.json"
    assert runtime["num_classes"] == 3
    assert runtime["labels"] == ["crane", "dog", "crane"]
    assert runtime["vocabulary_id"] == ""
    assert runtime["image_size"] == 224
    # The native reader requires an integer JSON token, even for 3.0.
    assert type(runtime["resample"]) is int
    assert runtime["resample"] == expected_filter


@pytest.mark.parametrize("resample", [2.5, "3", None])
def test_reject_invalid_resample_before_loading_weights(build_request, resample):
    root = build_request.model_dir
    (root / "config.json").write_text(json.dumps(_config()))
    (root / "preprocessor_config.json").write_text(json.dumps({"resample": resample}))
    with pytest.raises(NotImplementedError, match="resampling"):
        build(build_request, None)


def test_class_ordinals_without_names():
    assert model._class_metadata({}, 2) == {"num_classes": 2, "labels": [], "vocabulary_id": ""}
    config = {"vocabulary_id": "test-vocab", "id2label": {"0": "", "1": "dog"}}
    assert model._class_metadata(config, 2) == {
        "num_classes": 2, "labels": ["", "dog"], "vocabulary_id": "test-vocab"
    }


@pytest.mark.parametrize("mapping", [
    {"0": "cat"}, {"0": "cat", "2": "dog"}, {"0": "", "1": "dog"},
    {"0": "cat", "1": 123}, ["cat", "dog"],
])
def test_reject_invalid_class_mapping(mapping):
    with pytest.raises(ValueError, match="id2label"):
        model._class_metadata({"id2label": mapping}, 2)


def test_reject_non_string_vocabulary():
    with pytest.raises(ValueError, match="vocabulary_id"):
        model._class_metadata({"vocabulary_id": 42}, 2)
