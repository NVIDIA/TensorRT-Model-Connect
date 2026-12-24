# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Funnel FP8 self-quantization: weight scales, scale table, refusals and the calibration tool."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.funnel import calibrate_fp8_scales, quantization
from families.funnel.model import build, build_engine
from tensorrt_model_connect import BuildRequest

CFG = {"d_model": 768, "block_sizes": [4, 4, 4], "num_decoder_layers": 2, "d_inner": 3072}


def _weights(rng=None):
    """Small stand-in tensors under every name the quantizer and the scale key read."""
    rng = rng or np.random.default_rng(0)
    weights = {"embeddings.word_embeddings.weight": rng.standard_normal((5, 4)).astype(np.float32)}
    for name in quantization.projections(CFG):
        weights[f"{name}.weight"] = rng.standard_normal((8, 4)).astype(np.float32)
    return weights


def _table(weights, value=0.01):
    return {
        quantization.scale_key(CFG, weights): dict.fromkeys(quantization.projections(CFG), value)
    }


def test_weight_scale_round_trip():
    weight = np.random.default_rng(1).standard_normal((16, 32)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the relative step is at most 2**-3 near the top.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 2**-4 + 1e-6


def test_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_every_layer_projection_is_quantized():
    names = quantization.projections(CFG)
    assert len(names) == len(set(names)) == (12 + 2) * 6
    assert "encoder.blocks.0.0.attention.q_head" in names
    assert "encoder.blocks.2.3.ffn.linear_2" in names
    assert "decoder.layers.1.attention.post_proj" in names


def test_committed_table_covers_every_projection():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the committed scale table is empty"
    for key, scales in table.items():
        assert key.startswith("funnel-d768-b4x4x4-dec2-i3072-w")
        assert list(scales) == quantization.projections(CFG)
        assert all(math.isfinite(value) and value > 0 for value in scales.values())


def test_quantize_pairs_weights_with_the_stored_scales(monkeypatch):
    weights = _weights()
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: _table(weights)[key])
    context = quantization.quantize(weights, CFG, "fp8")
    assert sorted(context.projections) == sorted(quantization.projections(CFG))
    entry = context.projections["encoder.blocks.1.2.ffn.linear_1"]
    assert entry.input_scale == 0.01
    assert entry.packed.shape == (8, 4)


def test_null_scale_keeps_a_projection_unquantized(monkeypatch):
    weights = _weights()
    table = _table(weights)
    name = "decoder.layers.0.ffn.linear_2"
    next(iter(table.values()))[name] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    context = quantization.quantize(weights, CFG, "fp8")
    assert name not in context.projections
    assert len(context.projections) == 14 * 6 - 1


def test_unknown_checkpoint_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quantize(_weights(np.random.default_rng(7)), CFG, "fp8")


@pytest.mark.parametrize("change", ["drop", "extra", "zero", "nan", "string"])
def test_invalid_tables_are_rejected(monkeypatch, change):
    weights = _weights()
    table = _table(weights)
    scales = next(iter(table.values()))
    name = "encoder.blocks.0.0.ffn.linear_2"
    if change == "drop":
        del scales[name]
    elif change == "extra":
        scales["decoder.layers.2.ffn.linear_2"] = 0.01
    else:
        scales[name] = {"zero": 0.0, "nan": float("nan"), "string": "0.01"}[change]
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table[key])
    with pytest.raises(ValueError, match="scale"):
        quantization.quantize(weights, CFG, "fp8")


def test_only_fp8_is_supported():
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.quantize(_weights(), CFG, "nvfp4")


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant": "fp8"}}))
    with pytest.raises(ValueError, match="already quantized"):
        quantization.check_not_quantized(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    quantization.check_not_quantized(tmp_path)


def test_fp8_requires_the_fp16_graph(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "funnel", "text_to_token_features", "fp32"
    )
    with pytest.raises(NotImplementedError, match="requires precision=fp16"):
        build(replace(request, quantization="fp8"), None)
    with pytest.raises(ValueError, match="fp16 graph only"):
        build_engine({}, {}, precision="fp32", quant=object())


def test_calibration_records_the_largest_input():
    torch = pytest.importorskip("torch")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(4, 3)
            self.head = torch.nn.Linear(3, 2)
            self.device = torch.device("cpu")

        def forward(self, input_ids, attention_mask):
            return self.head(self.embed(input_ids) * attention_mask[..., None])

    model = _Model()
    with torch.no_grad():
        model.embed.weight.copy_(torch.tensor([[0.0, 0, 0], [1, -5, 2], [0.5, 0.5, 3], [9, 9, 9]]))
    amax = calibrate_fp8_scales.collect_amax(model, [([[1, 2, 3]], [[1, 1, 0]])], ["head"])
    assert amax == {"head": 5.0}


def test_padded_batch_masks_appended_slots():
    def tokenizer(text, truncation, max_length):
        return {"input_ids": [101, *range(len(text.split())), 102][:max_length]}

    ids, masks = calibrate_fp8_scales.padded_batch(tokenizer, ["a b", "a b c d e f g"], 6, 0)
    assert ids == [[101, 0, 1, 102, 0, 0], [101, 0, 1, 2, 3, 4]]
    assert masks == [[1, 1, 1, 1, 0, 0], [1] * 6]


def test_calibration_texts_and_cli(tmp_path, monkeypatch):
    rows = [{"text": "good", "label": 1}, {"text": "bad", "label": 0}]
    (tmp_path / "sst2_train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert calibrate_fp8_scales.load_texts(tmp_path, "sst2", "train", 1) == (["good"], [1])

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch", lambda *args: calls.append(("fetch", *args)))
    monkeypatch.setattr(
        calibrate_fp8_scales, "calibrate", lambda *args: calls.append(("calibrate", *args))
    )
    calibrate_fp8_scales.main(["fetch", "--out", str(tmp_path)])
    calibrate_fp8_scales.main(["calibrate", "--model-dir", str(tmp_path), "--texts", str(tmp_path)])
    assert calls == [("fetch", tmp_path), ("calibrate", tmp_path, tmp_path, 256)]
