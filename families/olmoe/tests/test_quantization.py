# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.olmoe import calibrate_fp8_scales
from families.olmoe.model import build
from families.olmoe.quantization import (
    FP8_E4M3_MAX,
    experts_fp8,
    final_norm_head,
    load_activation_scales,
    quantize_fp8_stack,
    refuse_quantized_checkpoint,
    scale_key,
)

PINNED = {"model_type": "olmoe", "hidden_size": 2048, "num_hidden_layers": 16, "num_experts": 64,
          "intermediate_size": 1024}


def _e4m3_grid():
    import torch

    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return set(values[torch.isfinite(values)].tolist())


def test_stack_quantization_is_an_exact_fp8_grid():
    rng = np.random.default_rng(0)
    stack = rng.normal(size=(4, 16, 24)).astype(np.float32)
    grid, scale = quantize_fp8_stack(stack)
    assert grid.dtype == np.float16 and grid.shape == stack.shape
    assert scale == pytest.approx(np.abs(stack).max() / FP8_E4M3_MAX)
    assert set(np.unique(grid).astype(np.float32).tolist()) <= _e4m3_grid()
    assert np.abs(grid).max() == FP8_E4M3_MAX
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    error = np.abs(grid.astype(np.float32) * scale - stack)
    assert np.all(error <= np.abs(stack) / 16 + scale * 2.0**-9)
    import ml_dtypes

    bits = stack.astype(ml_dtypes.bfloat16).view(np.uint16)
    grid16, scale16 = quantize_fp8_stack(bits)
    assert scale16 == pytest.approx(float(np.abs(bits.view(ml_dtypes.bfloat16).astype(np.float32)).max()) / FP8_E4M3_MAX)
    assert grid16.shape == stack.shape
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_stack(np.zeros((2, 4, 4), np.float32))


def test_committed_scales_cover_the_pinned_checkpoint():
    from pathlib import Path

    table = json.loads((Path(calibrate_fp8_scales.__file__).parent / "fp8_activation_scales.json").read_text())
    entry = table[scale_key(PINNED)]
    assert len(entry["final_norm_head"]) == 8
    scales = load_activation_scales(PINNED, np.asarray(entry["final_norm_head"]))
    assert len(scales) == 2 * 16 and all(value > 0 for value in scales.values())
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales(PINNED, np.zeros(8))
    with pytest.raises(NotImplementedError, match="olmoe-h2048-l8"):
        load_activation_scales({**PINNED, "num_hidden_layers": 8}, np.asarray(entry["final_norm_head"]))


def test_bad_scale_values_are_rejected(tmp_path):
    norm = np.arange(8, dtype=np.float32)
    config = {**PINNED, "num_hidden_layers": 1}
    path = tmp_path / "scales.json"
    for bad in (0.0, -1.0, float("nan"), True, None):
        scales = {"layer.0.experts.gate_up": 0.1, "layer.0.experts.down": bad}
        path.write_text(json.dumps({scale_key(config): {"final_norm_head": final_norm_head(norm), "scales": scales}}))
        with pytest.raises(ValueError, match="finite and positive"):
            load_activation_scales(config, norm, path)


def test_quantized_checkpoints_are_refused(tmp_path):
    index = {"weight_map": {"model.layers.0.mlp.experts.0.up_proj.weight": "a.safetensors",
                            "model.layers.0.mlp.experts.0.up_proj.weight_scale": "a.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(tmp_path, PINNED)
    index["weight_map"].pop("model.layers.0.mlp.experts.0.up_proj.weight_scale")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    refuse_quantized_checkpoint(tmp_path, PINNED)
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(tmp_path, {**PINNED, "quantization_config": {"quant_method": "fp8"}})


def test_calibration_scales_need_every_expert_and_amax():
    amax = {"layer.0.experts.gate_up": 4.48, "layer.0.experts.down": 44.8}
    assert calibrate_fp8_scales.expert_scales(amax, {0: [3, 1]}, 1) == {
        "layer.0.experts.gate_up": pytest.approx(0.01), "layer.0.experts.down": pytest.approx(0.1)}
    with pytest.raises(ValueError, match="without tokens"):
        calibrate_fp8_scales.expert_scales(amax, {0: [3, 0]}, 1)
    with pytest.raises(ValueError, match="no input amax"):
        calibrate_fp8_scales.expert_scales({"layer.0.experts.gate_up": 1.0}, {0: [1]}, 1)


def test_calibration_cli_merges_one_config(tmp_path, monkeypatch):
    texts = tmp_path / "texts.txt"
    texts.write_text("one\n\ntwo\n")
    output = tmp_path / "scales.json"
    output.write_text(json.dumps({"other": {"final_norm_head": [], "scales": {}}}))
    seen = {}

    def fake(model_dir, lines, max_tokens):
        seen.update(lines=lines, max_tokens=max_tokens)
        amax = {"layer.0.experts.gate_up": 448.0, "layer.0.experts.down": 896.0}
        return amax, {0: [1, 1]}, {**PINNED, "num_hidden_layers": 1}, np.ones(8)

    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", fake)
    assert calibrate_fp8_scales.main(["--model-dir", str(tmp_path), "--texts", str(texts),
                                      "--max-tokens", "7", "--output", str(output)]) == 0
    assert seen == {"lines": ["one", "two"], "max_tokens": 7}
    table = json.loads(output.read_text())
    assert set(table) == {"other", "olmoe-h2048-l1-e64-i1024"}
    assert table["olmoe-h2048-l1-e64-i1024"]["scales"] == {"layer.0.experts.gate_up": 1.0, "layer.0.experts.down": 2.0}


def test_quantization_profiles(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "olmoe", "text_generation", "bf16")
    for update in ({"quantization": "nvfp4"}, {"quantization": "fp8", "precision": "fp32"}):
        with pytest.raises(NotImplementedError, match="fp8 with precision bf16"):
            build(replace(request, **update), None)


def test_tiny_fp8_engine_tracks_the_bf16_engine(tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.olmoe.model import compile_engine
    from families.olmoe.tests.decoder_check import engine_logits, tiny_model

    config, _, weights = tiny_model("bf16")
    config = config.to_dict()
    scales = {f"layer.{layer}.experts.{projection}": value for layer in range(2)
              for projection, value in (("gate_up", 0.01), ("down", 0.001))}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({scale_key(config): {"final_norm_head": final_norm_head(weights["model.norm.weight"]),
                                                    "scales": scales}}))
    reference = engine_logits(compile_engine(config, dict(weights), 8))
    quantized_weights = dict(weights)
    quant = experts_fp8(config, quantized_weights, path)
    assert "model.layers.0.mlp.gate_up" not in quantized_weights
    assert quant.experts[1]["down"].input_scale == 0.001
    actual = engine_logits(compile_engine(config, quantized_weights, 8, quant=quant))
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(actual, reference).min() > 0.99
    assert not torch.equal(actual, reference)
