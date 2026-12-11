# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.aura_flow.checkpoint import ComponentWeights
from families.aura_flow.geometry import centered_position_indices, relative_position_buckets


def test_centered_positions_use_each_grid_axis():
    expected = [26, 27, 28, 29, 34, 35, 36, 37, 42, 43, 44, 45]
    assert centered_position_indices(3, 4, 64).tolist() == expected


@pytest.mark.parametrize("height,width,count", [(0, 1, 64), (1, 9, 64), (2, 2, 65)])
def test_invalid_position_grid(height, width, count):
    with pytest.raises(ValueError, match="position"):
        centered_position_indices(height, width, count)


def test_relative_bias_is_bidirectional_and_saturates():
    buckets = relative_position_buckets(256, 32, 128)
    assert buckets[0, [0, 1, 7, 8, 128, 255]].tolist() == [0, 17, 23, 24, 31, 31]
    assert buckets[[0, 1, 7, 8, 128, 255], 0].tolist() == [0, 1, 7, 8, 15, 15]


def test_unsharded_component_selects_exact_fp32_basename(tmp_path):
    expected = np.array([1, 2], dtype=np.float32)
    save_file({"tensor": expected}, tmp_path / "model.safetensors")
    save_file({"tensor": expected.astype(np.float16)}, tmp_path / "model.fp16.safetensors")
    np.testing.assert_array_equal(ComponentWeights(tmp_path, "model")["tensor"], expected)


def test_shard_index_routes_each_weight_to_one_file(tmp_path):
    expected = np.array([3, 4], dtype=np.float32)
    save_file({"tensor": expected}, tmp_path / "part-1.safetensors")
    save_file({"other": expected * 2}, tmp_path / "part-2.safetensors")
    index = {"weight_map": {"tensor": "part-1.safetensors", "other": "part-2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    weights = ComponentWeights(tmp_path, "model")
    np.testing.assert_array_equal(weights["tensor"], expected)
    np.testing.assert_array_equal(weights["other"], expected * 2)


def test_shard_index_cannot_read_outside_component(tmp_path):
    index = {"weight_map": {"tensor": "../other.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="shard"):
        ComponentWeights(tmp_path, "model")


def test_component_refuses_low_precision_weight_in_canonical_file(tmp_path):
    save_file({"tensor": np.array([1, 2], dtype=np.float16)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unquantized FP32"):
        ComponentWeights(tmp_path, "model")["tensor"]


def test_preflight_rejects_wrong_rank_for_a_required_weight(tmp_path):
    save_file({"tensor": np.zeros((1, 2), dtype=np.float32)}, tmp_path / "model.safetensors")
    weights = ComponentWeights(tmp_path, "model")
    with pytest.raises(ValueError, match="FP32 shape"):
        weights.validate({"tensor": (2,)})
    weights.validate({"tensor": (1, 2)})


def test_preflight_rejects_missing_required_weight(tmp_path):
    save_file({"other": np.zeros((1,), dtype=np.float32)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing tensor"):
        ComponentWeights(tmp_path, "model").validate({"tensor": (1,)})


def test_builder_rejects_geometry_the_runtime_cannot_load(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import families.aura_flow.model as model

    checkpoint = SimpleNamespace(
        decoder=SimpleNamespace(spatial_scale=8),
        denoiser=SimpleNamespace(patch_size=2, positions=16384),
    )
    monkeypatch.setattr(model, "load_checkpoint", lambda _: checkpoint)
    request = SimpleNamespace(
        task="text_to_image", backend="trt", precision="fp32", max_batch_size=1,
        tensor_parallel_size=1, context_parallel_size=1, fp32_layers=(), video_num_frames=None,
        mtp_seq_len=None, max_prefill_tokens=None, quantization=None, dynamic_kv_cache=False, model_dir=Path("."),
        image_height=1552, image_width=768, max_sequence_length=256,
    )
    with pytest.raises(ValueError, match="1536"):
        model.build(request, object())


def test_tokenizer_preflight_checks_runtime_ids():
    from families.aura_flow.tokenizer_asset import validate_tokenizer

    vocab = {"<s>": 1, "</s>": 2}
    vocab.update({f"<0x{byte:02X}>": byte + 3 for byte in range(256)})
    tokenizer = {
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "special_tokens": {"</s>": {"ids": [2]}},
        },
        "model": {
            "type": "BPE", "byte_fallback": True, "dropout": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "vocab": vocab, "merges": [],
        },
        "added_tokens": [],
    }
    validate_tokenizer(json.dumps(tokenizer).encode(), 259)
    vocab["<0xFF>"] = 259
    with pytest.raises(ValueError, match="vocabulary"):
        validate_tokenizer(json.dumps(tokenizer).encode(), 259)

    vocab["<0xFF>"] = 258
    vocab.update({"a": 259, "b": 260, "ab": 261, "c": 262, "abc": 263})
    tokenizer["model"]["merges"] = ["a b", "ab c"]
    validate_tokenizer(json.dumps(tokenizer).encode(), 264)
    tokenizer["model"]["merges"] = ["a b", ["ab", "c"]]
    with pytest.raises(ValueError, match="mixed"):
        validate_tokenizer(json.dumps(tokenizer).encode(), 264)

    tokenizer["model"]["merges"] = []
    tokenizer["pre_tokenizer"]["split"] = 0
    with pytest.raises(ValueError, match="layout"):
        validate_tokenizer(json.dumps(tokenizer).encode(), 264)
    tokenizer["pre_tokenizer"]["split"] = False
    duplicate = json.dumps(tokenizer).replace('"split": false', '"split": true, "split": false')
    with pytest.raises(ValueError, match="duplicate"):
        validate_tokenizer(duplicate.encode(), 264)
