# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.xlm.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "xlm",
        "architectures": ["XLMWithLMHeadModel"],
        "emb_dim": 2048,
        "n_heads": 16,
        "n_layers": 12,
        "vocab_size": 30145,
        "max_position_embeddings": 512,
        "mask_index": 5,
        "mask_token_id": 0,
        "layer_norm_eps": 1e-12,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    vocabulary = {f"token-{i}": i for i in range(6, cfg["vocab_size"])}
    vocabulary.update(
        {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3, "<special0>": 4, "<special1>": 5}
    )
    (root / "vocab.json").write_text(json.dumps(vocabulary))
    return cfg


def test_mask_dictionary_index_and_position_profile_are_preserved(tmp_path):
    _config(tmp_path)
    cfg = resolve(tmp_path)
    assert cfg["mask_index"] == 5
    assert cfg["mask_token_id"] == 0
    assert cfg["hidden_size"] == 2048
    assert cfg["max_sequence_length"] == 64
    assert cfg["layer_norm_eps"] == 1e-12
    assert cfg["vocabulary_id"] == "FacebookAI/xlm-mlm-en-2048"
    assert resolve(tmp_path, 512)["max_sequence_length"] == 512


def test_reserved_vocabulary_order_and_duplicate_ids_are_rejected(tmp_path):
    _config(tmp_path)
    vocabulary = json.loads((tmp_path / "vocab.json").read_text())
    vocabulary["<s>"], vocabulary["</s>"] = 1, 0
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    with pytest.raises(ValueError, match="reserved IDs"):
        resolve(tmp_path)
    vocabulary["<s>"] = 0
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    with pytest.raises(ValueError, match="vocabulary"):
        resolve(tmp_path)


@pytest.mark.parametrize("maximum", [0, 513, True, 4.5])
def test_invalid_sequence_profiles_are_rejected(tmp_path, maximum):
    _config(tmp_path)
    with pytest.raises(ValueError):
        resolve(tmp_path, maximum)


@pytest.mark.parametrize(
    "changes",
    [
        {"causal": True},
        {"asm": True},
        {"is_encoder": False},
        {"n_langs": 2},
        {"gelu_activation": False},
        {"sinusoidal_embeddings": True},
        {"layer_norm_eps": 0},
        {"mask_index": -1},
        {"n_heads": 7},
    ],
)
def test_unsupported_topology_is_rejected(tmp_path, changes):
    cfg = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "text_generation"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"quantization": "nvfp4"},
        {"dynamic_kv_cache": True},
        {"image_height": 224},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "xlm", "masked_text_to_token_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
