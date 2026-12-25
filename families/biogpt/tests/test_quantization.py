# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BioGPT FP8: weight format, projection coverage, scale table, calibration tool, engine."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.biogpt import calibrate_fp8_scales, model, quantization
from families.biogpt.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

_CONFIG = {"hidden_size": 8, "num_hidden_layers": 2, "intermediate_size": 16}
_STEMS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "fc1",
    "fc2",
)


def _weights(config=_CONFIG):
    """One small weight per projection of the checkpoint (shapes do not matter for the context)."""
    return {
        f"biogpt.layers.{layer}.{stem}.weight": np.ones((2, 2), np.float32)
        for layer in range(config["num_hidden_layers"])
        for stem in _STEMS
    }


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.01 for name in projections(_CONFIG)}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: table)
    return table


def test_fp8_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(size=(16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    packed, scale = quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()


def test_fp8_build_quantizes_the_recipe_projections_only(scales):
    ctx = make_quant_context(_weights(), _CONFIG)
    assert len(ctx.input_scales) == 2 * len(LAYER_PROJECTIONS)
    for stem in _STEMS:
        assert ctx.should_quantize(f"biogpt.layers.1.{stem}") == (stem in LAYER_PROJECTIONS)
    assert not ctx.should_quantize("output_projection")


def test_null_entry_and_table_mismatch(scales):
    scales["biogpt.layers.1.fc2"] = None
    assert not make_quant_context(_weights(), _CONFIG).should_quantize("biogpt.layers.1.fc2")
    del scales["biogpt.layers.0.fc2"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CONFIG)


def test_invalid_scale_and_quantized_checkpoint_are_rejected(scales):
    scales["biogpt.layers.0.fc2"] = math.inf
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(_weights(), _CONFIG)
    scales["biogpt.layers.0.fc2"] = 0.01
    weights = {**_weights(), "biogpt.layers.0.fc2.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CONFIG)


def test_unknown_model_config_names_the_calibration_tool():
    other = {**_CONFIG, "hidden_size": 16}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other)


def test_committed_table_covers_the_released_checkpoint():
    table = json.loads(
        (Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    config = {"hidden_size": 1024, "num_hidden_layers": 24, "intermediate_size": 4096}
    entries = table[scale_key(config)]
    assert set(entries) == set(projections(config))
    assert all(
        value is not None and math.isfinite(value) and value > 0 for value in entries.values()
    )


def test_quantized_build_needs_a_16_bit_engine(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "biogpt", "text_generation", "fp32", quantization="fp8"
    )
    with pytest.raises(NotImplementedError, match="fp16 or bf16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model.build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_names_outliers_and_windows():
    name = calibrate_fp8_scales.projection_name
    for stem in _STEMS:
        expected = f"biogpt.layers.3.{stem}" if stem in LAYER_PROJECTIONS else None
        assert name(f"biogpt.layers.3.{stem}") == expected
    assert name("output_projection") is None
    table = {f"biogpt.layers.{layer}.fc2": 1.0 for layer in range(5)}
    table["biogpt.layers.4.fc2"] = 25.0
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["biogpt.layers.4.fc2"] is None and marked["biogpt.layers.0.fc2"] == 1.0
    windows = calibrate_fp8_scales.windows(list(range(100)), 3, 10)
    assert [w[0] for w in windows] == [0, 45, 90] and all(len(w) == 10 for w in windows)
    with pytest.raises(ValueError, match="fewer"):
        calibrate_fp8_scales.windows(list(range(5)), 2, 10)


def test_calibration_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv", ["calibrate_fp8_scales", "calibrate", "--model-dir", "/m", "--samples", "8"]
    )
    calibrate_fp8_scales.main()
    assert calls == [(Path("/m"), 8, 256)]


def test_tiny_fp8_decoder_matches_reference():
    """A small FP8 decoder (scales from the reference's own activations) stays close at every step."""
    import tensorrt as trt
    import torch
    from transformers import BioGptConfig, BioGptForCausalLM

    torch.manual_seed(2027)
    config = BioGptConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=83,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    reference = BioGptForCausalLM(config).eval()
    sequence = [2, 7, 11, 19, 31, 5, 37, 41]
    amax, hooks = {}, []
    for name, module in reference.named_modules():
        if calibrate_fp8_scales.projection_name(name):
            hooks.append(
                module.register_forward_hook(
                    lambda mod, inp, out, name=name: amax.__setitem__(
                        name, float(inp[0].abs().max())
                    )
                )
            )
    with torch.inference_mode():
        ids = torch.tensor([sequence])
        expected = reference(ids, attention_mask=torch.ones_like(ids)).logits[0]
    for hook in hooks:
        hook.remove()
    weights = {name: value.numpy() for name, value in reference.state_dict().items()}
    ctx = quantization.BioGptQuantContext(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    assert len(ctx.input_scales) == 2 * len(LAYER_PROJECTIONS)
    plan = model.compile_engine(config.to_dict(), weights, 8, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    cache = {
        f"past_{kind}_{layer}": torch.zeros(8, 64, device="cuda")
        for layer in range(2)
        for kind in ("k", "v")
    }
    for position, token in enumerate(sequence):
        inputs = {
            **cache,
            "input_ids": torch.tensor([token], device="cuda", dtype=torch.int32),
            "position": torch.tensor([position], device="cuda", dtype=torch.int32),
        }
        outputs = {
            name: torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
            for name in (engine.get_tensor_name(i) for i in range(engine.num_io_tensors))
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
        }
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        logits = outputs["logits"][0].cpu()
        assert torch.isfinite(logits).all()
        error = float((logits - expected[position]).abs().max()) / max(
            1.0, float(expected[position].abs().max())
        )
        assert error < 0.25, (position, error)
        cache = {
            name.replace("present_", "past_"): tensor
            for name, tensor in outputs.items()
            if name.startswith("present_")
        }
