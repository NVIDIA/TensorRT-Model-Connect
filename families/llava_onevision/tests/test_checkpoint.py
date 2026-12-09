# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the checkpoint's configuration and weight schema."""

import pytest

from families.llava_onevision.checkpoint import expected_shapes
from families.llava_onevision.config import ModelConfig


@pytest.fixture
def document():
    return {
        "model_type": "llava_onevision",
        "vision_feature_layer": -1,
        "vision_feature_select_strategy": "full",
        "projector_hidden_act": "gelu",
        "vision_aspect_ratio": "anyres_max_9",
        "use_image_newline_parameter": True,
        "image_token_index": 151646,
        "video_token_index": 151647,
        "image_grid_pinpoints": [[384, 384], [384, 768]],
        "vision_config": {
            "model_type": "siglip_vision_model",
            "image_size": 384, "patch_size": 14, "hidden_size": 1152,
            "intermediate_size": 4304, "num_attention_heads": 16, "num_hidden_layers": 26,
            "vision_use_head": False,
        },
        "text_config": {
            "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864,
            "num_attention_heads": 14, "num_key_value_heads": 2, "num_hidden_layers": 24,
            "rope_theta": 1_000_000.0, "vocab_size": 152000, "tie_word_embeddings": True,
        },
    }


def test_tensor_schema_is_qwen2_with_tied_embeddings(document):
    config = ModelConfig.parse(document, {"eos_token_id": 151645})
    shapes = expected_shapes(config)
    assert shapes["vision_tower.vision_model.embeddings.position_embedding.weight"] == (729, 1152)
    assert shapes["language_model.model.layers.23.self_attn.k_proj.bias"] == (128,)
    assert shapes["language_model.model.embed_tokens.weight"] == (152000, 896)
    assert shapes["multi_modal_projector.linear_1.weight"] == (896, 1152)
    assert shapes["image_newline"] == (896,)
    assert "lm_head.weight" not in shapes
    assert config.text.max_position_embeddings == 32768


@pytest.mark.parametrize(("section", "name", "value"), [
    ("text_config", "num_attention_heads", 14.0),
    ("text_config", "num_key_value_heads", 3),
    ("text_config", "rope_theta", float("inf")),
    ("text_config", "rms_norm_eps", None),
    ("text_config", "use_sliding_window", True),
    ("text_config", "tie_word_embeddings", 1),
    ("vision_config", "hidden_size", 1151),
    ("vision_config", "vision_use_head", True),
])
def test_rejects_invalid_or_unsupported_config(document, section, name, value):
    document[section][name] = value
    with pytest.raises(ValueError, match=name):
        ModelConfig.parse(document, {"eos_token_id": 151645})


def test_rejects_repeated_grid_resolution(document):
    document["image_grid_pinpoints"].append([384, 384])
    with pytest.raises(ValueError, match="image_grid_pinpoints"):
        ModelConfig.parse(document, {"eos_token_id": 151645})


def test_rejects_shared_placeholder_ids(document):
    document["video_token_index"] = document["image_token_index"]
    with pytest.raises(ValueError, match="distinct"):
        ModelConfig.parse(document, {"eos_token_id": 151645})


@pytest.mark.parametrize(("dtype", "shape"), [("float32", (2, 3)), ("float16", (3, 2))])
def test_rejects_incorrect_storage_before_reading_tensor(tmp_path, dtype, shape):
    import numpy as np
    from safetensors.numpy import save_file

    from families.llava_onevision.checkpoint import CheckpointWeights

    save_file({"matrix": np.zeros(shape, dtype=dtype)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="matrix.*F16.*2, 3"):
        with CheckpointWeights(tmp_path, {"matrix": (2, 3)}):
            pytest.fail("Accepted incorrect tensor header")


def test_reads_valid_f16_tensor(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from families.llava_onevision.checkpoint import CheckpointWeights

    matrix = np.arange(6, dtype=np.float16).reshape(2, 3)
    save_file({"matrix": matrix}, tmp_path / "model.safetensors")
    with CheckpointWeights(tmp_path, {"matrix": (2, 3)}) as weights:
        np.testing.assert_array_equal(weights["matrix"], matrix, strict=True)
