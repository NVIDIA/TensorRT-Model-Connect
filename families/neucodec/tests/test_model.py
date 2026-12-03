# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.neucodec.config import expected_weights, parse_config
from families.neucodec.model import load_weights, validate_request


def tiny_config():
    return {
        "model_type": "neucodec",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_hidden_layers": 2,
        "quantization_dim": 128,
        "semantic_model_config": {"hidden_size": 64},
    }


@pytest.fixture
def checkpoint(tmp_path):
    config = parse_config(tiny_config())
    weights = {
        name: np.zeros(shape, dtype=np.float32) for name, shape in expected_weights(config).items()
    }
    # Out-of-scope encoder weights must never be loaded into the decoder.
    weights["semantic_encoder.unused.weight"] = np.ones(1, dtype=np.float32)
    save_file(weights, tmp_path / "model.safetensors")
    return tmp_path, config, weights


def test_loads_exact_decoder_tensors(checkpoint):
    directory, config, _ = checkpoint
    assert set(load_weights(directory, config)) == set(expected_weights(config))


@pytest.mark.parametrize("defect", ["missing", "extra", "shape", "nan", "dtype"])
def test_bad_decoder_weights_fail(checkpoint, defect):
    directory, config, weights = checkpoint
    key = "acoustic_decoder.fc.weight"
    if defect == "missing":
        del weights[key]
    elif defect == "extra":
        weights["acoustic_decoder.extra.weight"] = np.zeros(1, dtype=np.float32)
    elif defect == "shape":
        weights[key] = weights[key][:1]
    elif defect == "nan":
        weights[key][0, 0] = np.nan
    else:
        weights[key] = weights[key].astype(np.float16)
    save_file(weights, directory / "model.safetensors")
    with pytest.raises(ValueError):
        load_weights(directory, config)


def test_shards_and_unsafe_shard_paths(checkpoint):
    directory, config, weights = checkpoint
    names = sorted(weights)
    mapping = {}
    for index, keys in enumerate((names[::2], names[1::2])):
        filename = f"weights-{index}.safetensors"
        save_file({key: weights[key] for key in keys}, directory / filename)
        mapping.update({key: filename for key in keys})
    path = directory / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": mapping}))
    assert set(load_weights(directory, config)) == set(expected_weights(config))
    mapping["acoustic_decoder.fc.weight"] = "../outside.safetensors"
    path.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="checkpoint directory"):
        load_weights(directory, config)


def request(**changes):
    return {
        "task": "audio_codebook_tokens_to_audio",
        "backend": "trt",
        "precision": "fp32",
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "max_batch_size": 1,
        "quantization": None,
        "fp32_layers": (),
        "dynamic_kv_cache": False,
        "image_height": None,
        "image_width": None,
        "video_num_frames": None,
        "mtp_seq_len": None,
        "max_sequence_length": None,
        **changes,
    }


@pytest.mark.parametrize("frames", [1, 50, 250])
def test_valid_profiles(frames):
    assert validate_request(**request(max_sequence_length=frames)) == frames


@pytest.mark.parametrize("frames", [0, -1, 251, True, 1.5])
def test_invalid_profiles(frames):
    with pytest.raises(ValueError):
        validate_request(**request(max_sequence_length=frames))


@pytest.mark.parametrize(
    "change",
    [
        {"task": "text_to_audio"},
        {"backend": "trt_rtx"},
        {"precision": "fp16"},
        {"quantization": "fp8"},
        {"tensor_parallel_size": 2},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"fp32_layers": (0,)},
    ],
)
def test_unsupported_build_modes_fail_before_weight_loading(change):
    with pytest.raises((ValueError, NotImplementedError)):
        validate_request(**request(**change))
