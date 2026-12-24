# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPT-J FP8: weight format, projection coverage, scale table, calibration tool, engines."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.gptj import calibrate_fp8_scales, model, quantization
from families.gptj.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

_CONFIG = {"n_embd": 8, "n_layer": 2, "n_inner": 16}


def _weights(config=_CONFIG):
    """One small weight per projection of the checkpoint (shapes do not matter for the context)."""
    names = [f"transformer.h.{layer}.{stem}" for layer in range(config["n_layer"])
             for stem in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.out_proj", "mlp.fc_in", "mlp.fc_out")]
    return {f"{name}.weight": np.ones((2, 2), np.float32) for name in names}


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


def test_fp8_build_quantizes_query_key_value_and_mlp(scales):
    ctx = make_quant_context(_weights(), _CONFIG)
    assert len(ctx.input_scales) == 10
    assert not ctx.should_quantize("transformer.h.0.attn.out_proj")
    assert not ctx.should_quantize("lm_head")


def test_null_entry_and_table_mismatch(scales):
    scales["transformer.h.1.mlp.fc_out"] = None
    assert not make_quant_context(_weights(), _CONFIG).should_quantize("transformer.h.1.mlp.fc_out")
    del scales["transformer.h.0.mlp.fc_in"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CONFIG)


def test_invalid_scale_and_quantized_checkpoint_are_rejected(scales):
    scales["transformer.h.0.mlp.fc_in"] = math.inf
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(_weights(), _CONFIG)
    scales["transformer.h.0.mlp.fc_in"] = 0.01
    weights = {**_weights(), "transformer.h.0.mlp.fc_in.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CONFIG)


def test_unknown_model_config_names_the_calibration_tool():
    other = {**_CONFIG, "n_embd": 16}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other)


def test_committed_table_covers_the_released_checkpoint():
    table = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    config = {"n_embd": 4096, "n_layer": 28, "n_inner": None}
    entries = table[scale_key(config)]
    assert set(entries) == set(projections(config))
    assert all(value is not None and math.isfinite(value) and value > 0 for value in entries.values())


def test_quantized_build_needs_a_16_bit_engine(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "gptj", "text_continuation", "fp32",
                           quantization="fp8")
    with pytest.raises(NotImplementedError, match="fp16 or bf16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model.build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_names_outliers_and_windows():
    name = calibrate_fp8_scales.projection_name
    assert name("transformer.h.3.attn.v_proj") == "transformer.h.3.attn.v_proj"
    assert name("transformer.h.3.mlp.fc_out") == "transformer.h.3.mlp.fc_out"
    assert name("transformer.h.3.attn.out_proj") is None
    assert name("lm_head") is None
    table = {f"transformer.h.{layer}.mlp.fc_out": 1.0 for layer in range(5)}
    table["transformer.h.4.mlp.fc_out"] = 25.0
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["transformer.h.4.mlp.fc_out"] is None and marked["transformer.h.0.mlp.fc_out"] == 1.0
    windows = calibrate_fp8_scales.windows(list(range(100)), 3, 10)
    assert [w[0] for w in windows] == [0, 45, 90] and all(len(w) == 10 for w in windows)
    with pytest.raises(ValueError, match="fewer"):
        calibrate_fp8_scales.windows(list(range(5)), 2, 10)


def test_calibration_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate_fp8_scales", "calibrate", "--model-dir", "/m", "--samples", "8"])
    calibrate_fp8_scales.main()
    assert calls == [(Path("/m"), 8, 256)]


def test_tiny_fp8_decoder_matches_reference():
    """A small FP8 decoder (scales from the reference's own activations) stays close at every step."""
    import tensorrt as trt
    import torch
    from transformers import GPTJConfig, GPTJForCausalLM

    torch.manual_seed(2027)
    config = GPTJConfig(n_embd=64, n_head=4, n_layer=2, n_positions=8, rotary_dim=4, vocab_size=64,
                        attn_implementation="eager")
    reference = GPTJForCausalLM(config).eval()
    sequence = [5, 7, 9, 11, 13, 17, 19, 23]
    amax, hooks = {}, []
    for name, module in reference.named_modules():
        if calibrate_fp8_scales.projection_name(name):
            hooks.append(module.register_forward_hook(
                lambda mod, inp, out, name=name: amax.__setitem__(name, float(inp[0].abs().max()))))
    with torch.inference_mode():
        expected = reference(torch.tensor([sequence])).logits[0]
    for hook in hooks:
        hook.remove()
    weights = {name: value.numpy() for name, value in reference.state_dict().items()}
    ctx = quantization.GptjQuantContext({name: value / FP8_E4M3_MAX for name, value in amax.items()})
    assert len(ctx.input_scales) == 10
    plan = model.compile_engine(config.to_dict(), weights, 8, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    cache = {f"past_{component}_{layer}": torch.zeros(8, 64, device="cuda")
             for layer in range(2) for component in ("k", "v")}
    for position, token in enumerate(sequence):
        inputs = {**cache, "input_ids": torch.tensor([token], device="cuda", dtype=torch.int32),
                  "position": torch.tensor([position], device="cuda", dtype=torch.int32)}
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        logits = outputs["logits"][0].cpu()
        assert torch.isfinite(logits).all()
        error = float((logits - expected[position]).abs().max()) / max(1.0, float(expected[position].abs().max()))
        assert error < 0.25, (position, error)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
