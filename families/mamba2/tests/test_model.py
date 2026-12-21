# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.mamba2.model import WhiffConfig


def checkpoint_config():
    return {
        "model_type": "mamba2",
        "architectures": ["Mamba2ForCausalLM"],
        "dtype": "float32",
        "hidden_size": 512,
        "expand": 1,
        "num_heads": 8,
        "head_dim": 64,
        "state_size": 48,
        "n_groups": 1,
        "num_hidden_layers": 20,
        "conv_kernel": 4,
        "vocab_size": 32064,
        "max_position_embeddings": 65536,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 32000,
        "hidden_act": "silu",
        "rms_norm": True,
        "use_bias": False,
        "use_conv_bias": True,
        "tie_word_embeddings": False,
        "time_step_limit": [0.0, {"__float__": "Infinity"}],
    }


def test_checkpoint_geometry_and_precision():
    config = WhiffConfig.from_checkpoint(checkpoint_config(), 128)
    assert config.conv_width == 608
    assert config.state_shapes() == {"conv": (608, 4), "ssm": (512, 48)}
    assert config.weight_shapes()["backbone.layers.0.mixer.in_proj.weight"] == (1128, 512)
    assert config.weight_shapes()["lm_head.weight"] == (32064, 512)


@pytest.mark.parametrize(
    ("field", "value"),
    [("dtype", "float16"), ("eos_token_id", True), ("head_dim", 63), ("time_step_limit", [1, 0])],
)
def test_rejects_incompatible_checkpoint(field, value):
    with pytest.raises(ValueError):
        WhiffConfig.from_checkpoint(checkpoint_config() | {field: value}, 128)


def test_rejects_over_capacity():
    with pytest.raises(ValueError, match="sequence capacity"):
        WhiffConfig.from_checkpoint(checkpoint_config(), 65537)


def test_optional_config_defaults_reject_explicit_null():
    optional = {
        "use_bias",
        "use_conv_bias",
        "rms_norm",
        "hidden_act",
        "time_step_limit",
        "layer_norm_epsilon",
        "tie_word_embeddings",
    }
    reduced = {key: value for key, value in checkpoint_config().items() if key not in optional}
    assert WhiffConfig.from_checkpoint(reduced, 128) == WhiffConfig.from_checkpoint(
        checkpoint_config(), 128
    )
    for key in optional:
        with pytest.raises(ValueError):
            WhiffConfig.from_checkpoint(reduced | {key: None}, 128)


def test_stop_ids_from_generation_override():
    from families.mamba2.model import stop_ids

    assert stop_ids({}, 4, 8) == [4]
    assert stop_ids({"eos_token_id": [2, 6]}, 4, 8) == [2, 6]
    for invalid in (None, True, 8, [3, 3], []):
        with pytest.raises(ValueError, match="invalid stop IDs"):
            stop_ids({"eos_token_id": invalid}, 4, 8)


def test_nonoverlapping_selectors_fail():
    from types import SimpleNamespace

    from families.mamba2.tests.test_e2e import _require_selected

    selections = {
        "--e2e-model": ["whiff-mamba2-50m-english"],
        "--e2e-testcase": ["whiff-mamba2-50m-russian"],
    }
    request = SimpleNamespace(config=SimpleNamespace(getoption=selections.get))
    with pytest.raises(pytest.fail.Exception, match="filters do not overlap"):
        _require_selected("whiff-mamba2-50m-english", request)


@pytest.mark.parametrize("kind", ["empty", "merge", "added", "rstrip", "special"])
def test_tokenizer_table_rejects_invalid_entries(kind):
    from families.mamba2.model import validate_vocab_tables

    table = {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}
    added = [
        {
            "id": 3,
            "content": "<s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    ]
    validate_vocab_tables(table, added, 8, [3])
    if kind == "empty":
        table["vocab"][""] = 3
    elif kind == "merge":
        table["merges"].append(["a", "b"])
    elif kind == "added":
        added.append(dict(added[0]))
    else:
        del added[0][kind]
    with pytest.raises(ValueError):
        validate_vocab_tables(table, added, 8, [3])


def test_weight_metadata_and_fp32_decay_cap(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from families.mamba2.model import load_weights

    config = WhiffConfig(4, 4, 1, 1, 2, 2, 1, 32, 64, 1, 1e-5, 0, float("inf"))
    path = tmp_path / "test.safetensors"
    weights = {name: np.zeros(shape, np.float32) for name, shape in config.weight_shapes().items()}
    decay = "backbone.layers.0.mixer.A_log"
    save_file(weights, path)
    assert len(load_weights(path, config)) == len(weights)

    weights[decay] = np.zeros(1, np.float32)
    save_file(weights, path)
    with pytest.raises(ValueError, match="invalid FP32 checkpoint tensor"):
        load_weights(path, config)

    weights[decay] = np.array([100] * config.heads, np.float32)
    save_file(weights, path)
    with pytest.raises(ValueError, match="decay constant overflows FP32"):
        load_weights(path, config)


def test_layout_comparison_distinguishes_boolean_and_float_from_integer():
    from families.mamba2.model import strict_json_equal

    expected = {"decoders": [{"start": 1, "stop": 0}]}
    for invalid in (True, 1.0):
        actual = {"decoders": [{"start": invalid, "stop": 0}]}
        assert not strict_json_equal(actual, expected)
    assert strict_json_equal({"decoders": [{"stop": 0, "start": 1}]}, expected)


def test_default_geometry_and_explicit_null():
    data = {
        "model_type": "mamba2",
        "architectures": ["Mamba2ForCausalLM"],
        "num_hidden_layers": 2,
    }
    expected = {
        "hidden_size": 4096,
        "num_heads": 128,
        "head_dim": 64,
        "n_groups": 8,
        "expand": 2,
        "state_size": 128,
        "conv_kernel": 4,
        "vocab_size": 32768,
        "eos_token_id": 2,
        "max_position_embeddings": 65536,
        "dtype": "float32",
    }
    assert WhiffConfig.from_checkpoint(data, 128) == WhiffConfig.from_checkpoint(
        data | expected, 128
    )
    for key in expected:
        with pytest.raises(ValueError):
            WhiffConfig.from_checkpoint(data | {key: None}, 128)


@pytest.mark.parametrize(
    ("model", "added"),
    [
        (None, []),
        ({"vocab": [], "merges": []}, []),
        ({"vocab": {"a": 0}}, []),
        ({"vocab": {"a": 0}, "merges": {}}, []),
        ({"vocab": {"a": 0}, "merges": []}, None),
        ({"vocab": {"a": 0}, "merges": []}, ["a"]),
    ],
)
def test_tokenizer_metadata_shape(model, added):
    from families.mamba2.model import validate_vocab_tables

    with pytest.raises(ValueError):
        validate_vocab_tables(model, added, 8, [])


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_json_rejects_nonstandard_extra_tokenizer_literal(value, tmp_path):
    from families.mamba2.model import read_json

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"extra":' + value + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite Mamba-2 JSON literal"):
        read_json(tokenizer_path)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"layer_norm_epsilon": 1e-80}, "epsilon underflows FP32"),
        ({"time_step_limit": [1e50, 2e50]}, "exceeds FP32 range"),
        ({"time_step_limit": [0, 1e50]}, "exceeds FP32 range"),
        ({"time_step_limit": [1.0, 1.000000001]}, "limits overlap in FP32"),
        ({"time_step_limit": [1e-50, 1.0]}, "time step limit underflows FP32"),
        ({"time_step_limit": [1e-40, 1.0]}, "time step limit underflows FP32"),
        ({"time_step_limit": [0.0, 1e-40]}, "time step limit underflows FP32"),
    ],
)
def test_scalar_validation_at_graph_precision(fields, message):
    with pytest.raises(ValueError, match=message):
        WhiffConfig.from_checkpoint(checkpoint_config() | fields, 128)


def test_tokenizer_checks_size_of_serialized_bundle_bytes(tmp_path, monkeypatch):
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, processors

    from families.mamba2 import model

    vocab = {"<unk>": 0, **{f"<0x{i:02X}>": i + 1 for i in range(256)}}
    tokenizer = Tokenizer(
        models.BPE(vocab, [], unk_token="<unk>", fuse_unk=True, byte_fallback=True)
    )
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    tokenizer.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )
    tokenizer.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B:1")
    tokenizer.add_special_tokens([AddedToken("<unk>", normalized=False, special=True)])
    raw = tokenizer.to_str().encode("utf-8")
    path = tmp_path / "tokenizer.json"
    path.write_bytes(raw)
    assert len(model.validated_tokenizer(path, len(vocab), [0])) > len(raw)
    monkeypatch.setattr(model, "TOKENIZER_LIMIT", len(raw))
    with pytest.raises(ValueError, match="exceeds bundle size limit"):
        model.validated_tokenizer(path, len(vocab), [0])
