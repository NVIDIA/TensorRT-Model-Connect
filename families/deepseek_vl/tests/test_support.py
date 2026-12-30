# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def model_config():
    return {
        "architectures": ["DeepseekVLForConditionalGeneration"],
        "model_type": "deepseek_vl",
        "image_token_id": 100015,
        "text_config": {
            "model_type": "llama",
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 128,
            "vocab_size": 102400,
            "max_position_embeddings": 16384,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
        },
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "image_size": 384,
            "patch_size": 16,
            "hidden_act": "gelu",
            "vision_use_head": False,
        },
    }


def test_checkpoint_resolves_to_images_text_to_text():
    family, support = resolve_family(ModelMetadata(config=model_config(), model_index={}))
    assert family == "deepseek_vl"
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"


def test_vl2_is_outside_family():
    from families.deepseek_vl.support import describe

    metadata = ModelMetadata(config={"model_type": "deepseek_vl_v2"}, model_index={})
    assert describe(metadata) is None


@pytest.mark.parametrize("name, value", [
    ("num_attention_heads", 16.0),
    ("num_key_value_heads", True),
    ("rope_scaling", {"rope_type": "linear", "factor": 2}),
    ("hidden_act", "relu"),
    ("rms_norm_eps", float("nan")),
    ("attention_bias", 0),
])
def test_rejects_unsupported_llama_settings(tmp_path, name, value):
    from families.deepseek_vl.config import Config

    raw = model_config()
    raw["text_config"][name] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=name):
        Config.from_dir(tmp_path)


def test_supported_defaults_and_explicit_vision_activation(tmp_path):
    from families.deepseek_vl.config import Config

    (tmp_path / "config.json").write_text(json.dumps(model_config()))
    config = Config.from_dir(tmp_path)
    assert config.image_token_count == 576
    assert config.text["hidden_act"] == "silu"
    assert config.vision["hidden_act"] == "gelu"
    assert config.vision["layer_norm_eps"] == 1e-6


def test_rejects_duplicate_config_keys(tmp_path):
    from families.deepseek_vl.config import Config

    (tmp_path / "config.json").write_text('{"image_token_id":100015,"image_token_id":0}')
    with pytest.raises(ValueError, match="duplicate.*image_token_id"):
        Config.from_dir(tmp_path)


def test_checkpoint_names_include_untied_lm_head_and_siglip_final_norm(tmp_path):
    from families.deepseek_vl.config import Config
    from families.deepseek_vl.weights import expected_shapes

    (tmp_path / "config.json").write_text(json.dumps(model_config()))
    shapes = expected_shapes(Config.from_dir(tmp_path))
    assert shapes["lm_head.weight"] == (102400, 2048)
    assert shapes["model.language_model.embed_tokens.weight"] == (102400, 2048)
    assert shapes["model.aligner.linear1.weight"] == (2048, 1024)
    assert shapes["model.vision_model.vision_model.post_layernorm.weight"] == (1024,)
    assert "model.language_model.layers.0.self_attn.q_norm.weight" not in shapes


@pytest.mark.parametrize("activation", [None, "gelu_pytorch_tanh"])
def test_rejects_siglip_default_tanh_activation(tmp_path, activation):
    from families.deepseek_vl.config import Config

    raw = model_config()
    if activation is None:
        del raw["vision_config"]["hidden_act"]
    else:
        raw["vision_config"]["hidden_act"] = activation
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="hidden_act"):
        Config.from_dir(tmp_path)


def test_contradictory_e2e_selection_fails():
    from types import SimpleNamespace
    from .test_e2e import CASES, _require_selected

    first, second, *_ = CASES
    options = {"--e2e-model": [first], "--e2e-testcase": [second]}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    items = [SimpleNamespace(originalname="test_e2e", callspec=SimpleNamespace(params={"case_name": name})) for name in CASES]
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=items))
    with pytest.raises(pytest.fail.Exception, match="No testcase matches"):
        _require_selected(request, first)


def test_fp32_reference_disables_and_restores_tf32_on_error():
    from types import SimpleNamespace
    from .reference import full_precision

    state = SimpleNamespace(precision="high")
    cuda = SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True))
    torch = SimpleNamespace(
        backends=cuda,
        get_float32_matmul_precision=lambda: state.precision,
        set_float32_matmul_precision=lambda value: setattr(state, "precision", value),
    )
    with pytest.raises(RuntimeError, match="failure"), full_precision(torch):
        assert state.precision == "highest"
        assert torch.backends.cudnn.allow_tf32 is False
        raise RuntimeError("failure")
    assert state.precision == "high"
    assert torch.backends.cudnn.allow_tf32 is True


def test_rejects_siglip_default_pooling_head(tmp_path):
    from families.deepseek_vl.config import Config

    raw = model_config()
    del raw["vision_config"]["vision_use_head"]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision_use_head"):
        Config.from_dir(tmp_path)


@pytest.mark.parametrize("checkpoint", [
    "deepseek-community/deepseek-vl-1.3b-chatt",
    "deepseek-ai/deepseek-vl-1.3b-chat",
])
def test_unknown_hub_style_selection_fails(checkpoint):
    from types import SimpleNamespace
    from .test_e2e import CASES, _require_selected

    opts = {"--e2e-model": [checkpoint]}
    config = SimpleNamespace(getoption=lambda name, default=None: opts.get(name, default))
    with pytest.raises(pytest.fail.Exception, match="Unknown DeepSeek-VL"):
        _require_selected(SimpleNamespace(config=config), next(iter(CASES)))


def test_non_e2e_parametrization_cannot_satisfy_case_selection():
    from types import SimpleNamespace
    from .test_e2e import CASES, _require_selected

    name = "unrelated-unit-case"
    opts = {"--e2e-testcase": [name]}
    config = SimpleNamespace(getoption=lambda option, default=None: opts.get(option, default))
    item = SimpleNamespace(originalname="test_unit", callspec=SimpleNamespace(params={"case_name": name}))
    request = SimpleNamespace(config=config, session=SimpleNamespace(items=[item]))
    with pytest.raises(pytest.fail.Exception, match="No testcase matches"):
        _require_selected(request, next(iter(CASES)))
