# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 recipe, scale file, weight quantization and the calibration tool."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.flex_olmo import calibrate_scales, quantization
from families.flex_olmo.checkpoint import Config

torch = pytest.importorskip("torch")

FLEX_OLMO = {
    "architectures": ["FlexOlmoForCausalLM"],
    "model_type": "flex_olmo",
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "num_experts": 7,
    "num_experts_per_tok": 7,
    "vocab_size": 100352,
    "max_position_embeddings": 4096,
    "bos_token_id": 100257,
    "eos_token_id": 100257,
}


@pytest.fixture
def config():
    return Config.from_metadata(FLEX_OLMO)


@pytest.fixture
def table():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("projection", "name"),
    [
        ("model.layers.3.self_attn.q_proj", "layer.3.attn_in"),
        ("model.layers.3.self_attn.k_proj", "layer.3.attn_in"),
        ("model.layers.3.self_attn.v_proj", "layer.3.attn_in"),
        ("model.layers.3.self_attn.o_proj", "layer.3.o_proj"),
        ("model.layers.31.mlp.experts.6.gate_proj", "layer.31.experts_in"),
        ("model.layers.31.mlp.experts.0.up_proj", "layer.31.experts_in"),
        ("model.layers.0.mlp.experts.4.down_proj", "layer.0.expert.4.down_proj"),
        ("model.layers.0.mlp.gate", None),
        ("lm_head", None),
        ("model.layers.0.self_attn.q_norm", None),
        ("xmodel.layers.0.self_attn.q_proj", None),
    ],
)
def test_scale_names_of_projections(projection, name):
    assert quantization.scale_name(projection) == name


def test_recipe_has_ten_inputs_per_layer(config):
    names = quantization.scale_names(config)
    assert len(names) == len(set(names)) == 32 * 10
    assert quantization.scale_key(config) == "flex_olmo-h4096-l32-i11008-e7"


def test_committed_scales_cover_the_checkpoint(config, table):
    entry = table[quantization.scale_key(config)]
    assert len(entry["final_norm_head"]) == quantization.IDENTITY_VALUES
    assert all(np.float32(value) == value for value in entry["final_norm_head"])
    scales = entry["scales"]
    assert set(scales) == set(quantization.scale_names(config))
    values = [value for value in scales.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    for kind in ("attn_in", "o_proj", "experts_in", "down_proj"):
        group = [
            value for name, value in scales.items() if name.endswith(kind) and value is not None
        ]
        assert max(group) <= calibrate_scales.OUTLIER_RATIO * statistics.median(group)


def test_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(size=(64, 32)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0, rel=1e-6)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16


def test_weight_scale_floor_and_nonfinite():
    packed, scale = quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()
    with pytest.raises(ValueError, match="nonfinite"):
        quantization.quantize_fp8_weight(np.array([[np.nan, 1.0]], np.float32))


def _norm(table, config):
    return table[quantization.scale_key(config)]["final_norm_head"] + [1.0] * 8


def test_context_reads_the_committed_scales(config, table):
    context = quantization.decoder_quantization(config, _norm(table, config), "fp8")
    scales = table[quantization.scale_key(config)]["scales"]
    assert context.input_scales == {
        name: value for name, value in scales.items() if value is not None
    }


def test_other_checkpoint_or_config_is_refused(config, table):
    norm = _norm(table, config)
    norm[0] += 1.0
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.decoder_quantization(config, norm, "fp8")
    other = Config.from_metadata(dict(FLEX_OLMO, num_hidden_layers=16))
    with pytest.raises(NotImplementedError, match="flex_olmo-h4096-l16"):
        quantization.decoder_quantization(other, _norm(table, config), "fp8")
    with pytest.raises(ValueError, match="none or fp8"):
        quantization.decoder_quantization(config, _norm(table, config), "nvfp4")


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), True, "0.1", "missing"])
def test_bad_scales_are_refused(config, table, monkeypatch, bad):
    entry = json.loads(json.dumps(table[quantization.scale_key(config)]))
    if bad == "missing":
        del entry["scales"]["layer.5.o_proj"]
    else:
        entry["scales"]["layer.5.o_proj"] = bad
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *args: entry["scales"])
    with pytest.raises(ValueError, match="layer.5.o_proj"):
        quantization.decoder_quantization(config, _norm(table, config), "fp8")


def test_null_scale_keeps_the_projection_unquantized(config, table, monkeypatch):
    entry = json.loads(json.dumps(table[quantization.scale_key(config)]))
    entry["scales"]["layer.5.o_proj"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *args: entry["scales"])
    context = quantization.decoder_quantization(config, _norm(table, config), "fp8")
    assert (
        "layer.5.o_proj" not in context.input_scales and "layer.5.attn_in" in context.input_scales
    )


def test_outlier_rule_and_missing_calibration(config):
    scales = {f"layer.{i}.o_proj": 1.0 for i in range(5)} | {
        "layer.5.o_proj": 21.0,
        "layer.0.attn_in": 50.0,
    }
    dropped = calibrate_scales.drop_outliers(scales)
    assert dropped["layer.5.o_proj"] is None and dropped["layer.0.attn_in"] == 50.0
    amax = {name: 448.0 for name in quantization.scale_names(config)}
    assert set(calibrate_scales.scales_from_amax(config, amax).values()) == {1.0}
    del amax["layer.7.expert.3.down_proj"]
    with pytest.raises(ValueError, match="layer.7.expert.3.down_proj"):
        calibrate_scales.scales_from_amax(config, amax)


def test_calibration_records_every_input_of_a_tiny_model():
    from transformers import FlexOlmoConfig, FlexOlmoForCausalLM

    hf = FlexOlmoConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=3,
        num_experts_per_tok=3,
        max_position_embeddings=64,
        pad_token_id=2,
    )
    torch.manual_seed(0)
    model = FlexOlmoForCausalLM(hf).eval()
    tokens = [[1, 5, 9, 3, 7], [2, 4, 6]]
    with torch.inference_mode():
        expected = model(torch.tensor([tokens[0]])).logits
    amax = calibrate_scales.record_amax(model, tokens)
    config = Config.from_metadata(
        dict(
            FLEX_OLMO,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=3,
            num_experts_per_tok=3,
            vocab_size=64,
            max_position_embeddings=64,
            bos_token_id=0,
            eos_token_id=1,
        )
    )
    assert set(amax) == set(quantization.scale_names(config)) and all(
        value > 0 for value in amax.values()
    )
    with torch.inference_mode():
        # The recording expert forward computes the same logits as the stock one.
        torch.testing.assert_close(model(torch.tensor([tokens[0]])).logits, expected)


def test_build_refuses_unsupported_quantization_requests(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.flex_olmo.model import build

    for precision, quant, message in (
        ("bf16", "nvfp4", "none or fp8"),
        ("fp32", "fp8", "requires precision bf16"),
    ):
        request = BuildRequest(
            tmp_path,
            tmp_path / "out.bundle",
            "flex_olmo",
            "text_continuation",
            precision,
            quantization=quant,
        )
        with pytest.raises(ValueError, match=message):
            build(request, None)
    (tmp_path / "config.json").write_text(
        json.dumps(dict(FLEX_OLMO, quantization_config={"quant_method": "fp8"}))
    )
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "flex_olmo",
        "text_continuation",
        "bf16",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="already quantized"):
        build(request, None)
