# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks: configuration resolution, build-option ownership, checkpoint layouts, constants."""

import json

import numpy as np
import pytest

from families.mllama.config import ModelConfig, image_processing, llama3_inverse_frequencies
from families.mllama.model import build
from tensorrt_model_connect import BuildRequest

# meta-llama/Llama-3.2-11B-Vision-Instruct config.json at the pinned revision,
# without the generic PretrainedConfig keys.
LLAMA_3_2_11B_VISION = {
    "architectures": ["MllamaForConditionalGeneration"],
    "image_token_index": 128256,
    "model_type": "mllama",
    "text_config": {
        "cross_attention_layers": [3, 8, 13, 18, 23, 28, 33, 38],
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 131072,
        "model_type": "mllama_text_model",
        "num_attention_heads": 32,
        "num_hidden_layers": 40,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                         "original_max_position_embeddings": 8192, "rope_type": "llama3"},
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
        "vocab_size": 128256,
    },
    "vision_config": {
        "attention_heads": 16,
        "hidden_act": "gelu",
        "hidden_size": 1280,
        "image_size": 560,
        "intermediate_layers_indices": [3, 7, 15, 23, 30],
        "intermediate_size": 5120,
        "max_num_tiles": 4,
        "model_type": "mllama_vision_model",
        "norm_eps": 1e-05,
        "num_channels": 3,
        "num_global_layers": 8,
        "num_hidden_layers": 32,
        "patch_size": 14,
        "supported_aspect_ratios": [[1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [3, 1], [4, 1]],
        "vision_output_dim": 7680,
    },
}
PREPROCESSOR = {
    "do_convert_rgb": True, "do_normalize": True, "do_pad": True, "do_rescale": True, "do_resize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_processor_type": "MllamaImageProcessor",
    "image_std": [0.26862954, 0.26130258, 0.27577711], "max_image_tiles": 4, "resample": 2,
    "rescale_factor": 0.00392156862745098, "size": {"height": 560, "width": 560},
}


def _with(document, path, value):
    result = json.loads(json.dumps(document))
    target = result
    for key in path[:-1]:
        target = target[key]
    if value is None:
        target.pop(path[-1], None)
    else:
        target[path[-1]] = value
    return result


def test_published_configuration_resolves():
    config = ModelConfig.from_dict(LLAMA_3_2_11B_VISION)
    vision, text = config.vision, config.text
    assert (vision.hidden_size, vision.attention_heads, vision.head_dim) == (1280, 16, 80)
    assert (vision.num_patches, vision.padded_patches, vision.num_vision_tokens) == (1601, 1608, 6404)
    assert vision.max_aspect_ratio_id == 8 and vision.intermediate_layers_indices == (3, 7, 15, 23, 30)
    assert (text.hidden_size, text.head_dim, text.num_key_value_heads) == (4096, 128, 8)
    assert text.cross_attention_layers == (3, 8, 13, 18, 23, 28, 33, 38)
    assert len(text.self_attention_layers) == 32 and text.embedding_rows == 128264
    assert text.rope.theta == 500000.0 and text.rope.factor == 8.0
    assert config.image_token_id == 128256


@pytest.mark.parametrize("path, value", [
    (("model_type",), "llava"),
    (("text_config", "rope_scaling", "rope_type"), "default"),
    (("text_config", "hidden_act"), "gelu"),
    (("text_config", "tie_word_embeddings"), True),
    (("text_config", "cross_attention_layers"), [3, 3]),
    (("text_config", "cross_attention_layers"), [40]),
    (("vision_config", "hidden_act"), "quick_gelu"),
    (("vision_config", "vision_output_dim"), 6400),
    (("vision_config", "supported_aspect_ratios"), [[1, 1], [2, 2]]),
    (("vision_config", "intermediate_layers_indices"), [32]),
    (("image_token_index",), 128000),
])
def test_unimplemented_configurations_are_rejected(path, value):
    with pytest.raises(ValueError):
        ModelConfig.from_dict(_with(LLAMA_3_2_11B_VISION, path, value))


def test_llama3_frequencies_equal_the_reference():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import MllamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    reference, _ = ROPE_INIT_FUNCTIONS["llama3"](MllamaConfig(**LLAMA_3_2_11B_VISION).text_config, "cpu")
    native = llama3_inverse_frequencies(ModelConfig.from_dict(LLAMA_3_2_11B_VISION).text)
    np.testing.assert_array_equal(native, reference.numpy())


def test_bf16_constants_round_to_nearest_even():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from families.mllama.graph import bf16_bits

    values = np.random.default_rng(0).standard_normal(4096).astype(np.float32) * 300
    values[:4] = (1.00390625, 1.01171875, -2.5e-41, 0.0)  # ties to even, a subnormal and zero
    expected = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(bf16_bits(values), expected)


def test_image_processor_contract(tmp_path):
    vision = ModelConfig.from_dict(LLAMA_3_2_11B_VISION).vision
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    processing = image_processing(tmp_path, vision)
    assert processing.tile_size == 560 and processing.max_image_tiles == 4
    for key, value in (("resample", 3), ("do_pad", False), ("max_image_tiles", 2),
                       ("size", {"height": 448, "width": 448})):
        (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(PREPROCESSOR, **{key: value})))
        with pytest.raises(ValueError):
            image_processing(tmp_path, vision)


class _Writer:
    def __getattr__(self, name):
        raise AssertionError(f"rejected requests must not write ({name})")


@pytest.mark.parametrize("change, error", [
    ({"task": "text_generation"}, ValueError),
    ({"backend": "trt_rtx"}, ValueError),
    ({"dynamic_kv_cache": True}, NotImplementedError),
    ({"max_batch_size": 2}, ValueError),
    ({"tensor_parallel_size": 2}, ValueError),
    ({"context_parallel_size": 2}, ValueError),
    ({"image_height": 560}, ValueError),
    ({"image_width": 560}, ValueError),
    ({"video_num_frames": 4}, ValueError),
    ({"fp32_layers": (0,)}, ValueError),
    ({"mtp_seq_len": 2}, ValueError),
    ({"quantization": "int8"}, ValueError),
    ({"quantization": "nvfp4"}, ValueError),
    ({"precision": "fp16"}, ValueError),
    ({"precision": "fp32"}, ValueError),
])
def test_build_owns_every_request_option(tmp_path, change, error):
    request = BuildRequest(**{"model_dir": tmp_path, "output_path": tmp_path / "x.bundle",
                              "family": "mllama", "task": "images_text_to_text",
                              "precision": "bf16", **change})
    with pytest.raises(error):
        build(request, _Writer())


@pytest.mark.parametrize("capacity", [15, 131073])
def test_build_rejects_a_capacity_outside_the_context(tmp_path, capacity):
    (tmp_path / "config.json").write_text(json.dumps(LLAMA_3_2_11B_VISION))
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "x.bundle", family="mllama",
                           task="images_text_to_text", precision="bf16", max_sequence_length=capacity)
    with pytest.raises(ValueError, match="max_sequence_length"):
        build(request, _Writer())


def test_build_rejects_another_chat_template(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(LLAMA_3_2_11B_VISION))
    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "x.bundle", family="mllama",
                           task="images_text_to_text", precision="bf16")
    with pytest.raises(ValueError, match="chat template"):
        build(request, _Writer())


def test_checkpoint_layouts_map_to_one_canonical_name(tmp_path):
    pytest.importorskip("torch")
    safetensors_numpy = pytest.importorskip("safetensors.numpy")
    from families.mllama.checkpoint import CheckpointWeights

    value = np.arange(6, dtype=np.float32).reshape(2, 3)
    layouts = {
        "v4": {"vision_model.layernorm_pre.weight": value, "multi_modal_projector.bias": value,
               "language_model.model.norm.weight": value, "language_model.lm_head.weight": value},
        "v5": {"model.vision_model.layernorm_pre.weight": value, "model.multi_modal_projector.bias": value,
               "model.language_model.norm.weight": value, "lm_head.weight": value},
    }
    names = {}
    for name, tensors in layouts.items():
        directory = tmp_path / name
        directory.mkdir()
        safetensors_numpy.save_file(tensors, directory / "model.safetensors")
        weights = CheckpointWeights(directory)
        names[name] = weights.names()
        assert weights.shape("text.norm.weight") == (2, 3)
        np.testing.assert_array_equal(weights["projector.bias"], value)
    assert names["v4"] == names["v5"]
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    safetensors_numpy.save_file({"vision_model.a": value, "model.language_model.b": value},
                                mixed / "model.safetensors")
    with pytest.raises(ValueError, match="layout"):
        CheckpointWeights(mixed)


def test_chat_template_check_follows_rendering_not_text():
    pytest.importorskip("jinja2")
    from families.mllama.model import check_chat_template

    # A template written differently that renders every accepted conversation the same way.
    equivalent = (
        "{{- bos_token }}{%- for m in messages %}"
        "{{- '<|start_header_id|>' + m.role + '<|end_header_id|>\\n\\n' }}"
        "{%- for c in m.content %}{%- if c.type == 'image' %}{{- '<|image|>' }}"
        "{%- else %}{{- c.text }}{%- endif %}{%- endfor %}{{- '<|eot_id|>' }}{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
        "{%- endif %}"
    )
    check_chat_template(equivalent)
    with pytest.raises(ValueError, match="chat template"):
        check_chat_template(equivalent.replace("c.text", "c.text | trim"))
