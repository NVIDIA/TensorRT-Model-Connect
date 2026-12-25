# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 routed experts: weight quantization, scale file, calibration helpers and a tiny engine."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.llada2_moe import calibrate_fp8_scales
from families.llada2_moe.quantization import (
    FP8_E4M3_MAX,
    experts_fp8,
    final_norm_head,
    load_activation_scales,
    quantize_fp8_stack,
    refuse_quantized_checkpoint,
    scale_key,
)

PINNED = dict(
    model_type="llada2_moe",
    hidden_size=2048,
    num_hidden_layers=20,
    num_experts=256,
    moe_intermediate_size=512,
    first_k_dense_replace=1,
)


def _decode(grid):
    import torch

    return torch.from_numpy(grid).view(torch.float8_e4m3fn).float().numpy()


def test_stack_quantization_is_an_fp8_grid_with_an_amax_scale():
    rng = np.random.default_rng(0)
    stack = rng.normal(size=(4, 16, 24)).astype(np.float32)
    grid, scale = quantize_fp8_stack(stack)
    assert grid.dtype == np.uint8 and grid.shape == stack.shape
    assert scale == pytest.approx(np.abs(stack).max() / FP8_E4M3_MAX)
    values = _decode(grid)
    assert np.isfinite(values).all() and np.abs(values).max() == FP8_E4M3_MAX
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    error = np.abs(values * scale - stack)
    assert np.all(error <= np.abs(stack) / 16 + scale * 2.0**-9)
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_stack(np.zeros((2, 4, 4), np.float32))


def test_committed_scales_cover_the_pinned_checkpoint():
    table = json.loads(
        (Path(calibrate_fp8_scales.__file__).parent / "fp8_activation_scales.json").read_text()
    )
    entry = table[scale_key(PINNED)]
    assert len(entry["final_norm_head"]) == 8
    scales = load_activation_scales(PINNED, np.asarray(entry["final_norm_head"]))
    # Layer 0 is dense; the 19 MoE layers have a gate/up and a down input scale each.
    assert len(scales) == 2 * 19 and all(value > 0 for value in scales.values())
    assert "layer.0.experts.gate_up" not in scales
    values = np.asarray(list(scales.values()))
    assert np.isfinite(values).all()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        load_activation_scales(PINNED, np.zeros(8))
    with pytest.raises(NotImplementedError, match="llada2_moe-h2048-l8"):
        load_activation_scales(
            {**PINNED, "num_hidden_layers": 8}, np.asarray(entry["final_norm_head"])
        )


def test_bad_scale_values_are_rejected(tmp_path):
    norm = np.arange(8, dtype=np.float32)
    config = {**PINNED, "num_hidden_layers": 2}
    path = tmp_path / "scales.json"
    for bad in (0.0, -1.0, float("nan"), True, None):
        scales = {"layer.1.experts.gate_up": 0.1, "layer.1.experts.down": bad}
        path.write_text(
            json.dumps(
                {scale_key(config): {"final_norm_head": final_norm_head(norm), "scales": scales}}
            )
        )
        with pytest.raises(ValueError, match="finite and positive"):
            load_activation_scales(config, norm, path)


def test_quantized_checkpoints_are_refused(tmp_path):
    index = {
        "weight_map": {
            "model.layers.1.mlp.experts.0.up_proj.weight": "a.safetensors",
            "model.layers.1.mlp.experts.0.up_proj.weight_scale": "a.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(tmp_path, PINNED)
    index["weight_map"].pop("model.layers.1.mlp.experts.0.up_proj.weight_scale")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    refuse_quantized_checkpoint(tmp_path, PINNED)
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(
            tmp_path, {**PINNED, "quantization_config": {"quant_method": "fp8"}}
        )


def test_calibration_scales_need_every_expert_and_amax():
    config = {**PINNED, "num_hidden_layers": 2}
    amax = {"layer.1.experts.gate_up": 4.48, "layer.1.experts.down": 44.8}
    assert calibrate_fp8_scales.expert_scales(amax, {1: [3, 1]}, config) == {
        "layer.1.experts.gate_up": pytest.approx(0.01),
        "layer.1.experts.down": pytest.approx(0.1),
    }
    limit = calibrate_fp8_scales.MAX_IDLE_EXPERTS
    # Layer-shared scales: a few idle experts are allowed, too many are refused.
    assert calibrate_fp8_scales.expert_scales(amax, {1: [3] + [0] * limit}, config)
    with pytest.raises(ValueError, match="without tokens"):
        calibrate_fp8_scales.expert_scales(amax, {1: [3] + [0] * (limit + 1)}, config)
    with pytest.raises(ValueError, match="without tokens"):
        calibrate_fp8_scales.expert_scales(amax, {}, config)
    with pytest.raises(ValueError, match="no input amax"):
        calibrate_fp8_scales.expert_scales({"layer.1.experts.gate_up": 1.0}, {1: [1]}, config)


def test_calibration_windows_are_whole_blocks_with_masks_in_the_last_block():
    lists = [list(range(1, 40)), list(range(1, 12)), list(range(1, 300))]
    result = calibrate_fp8_scales.windows(lists, 160)
    assert [len(window) for window in result] == [32, 160]
    for window, source in zip(result, (lists[0], lists[2])):
        assert window[:-8] == source[: len(window) - 8]
        assert all(
            token in (calibrate_fp8_scales.MASK_ID, source[len(window) - 8 + i])
            for i, token in enumerate(window[-8:])
        )
    assert calibrate_fp8_scales.MASK_ID in sum((window[-8:] for window in result), [])


def test_calibration_cli_merges_one_config(tmp_path, monkeypatch):
    texts = tmp_path / "texts.jsonl"
    texts.write_text('{"text": "one"}\n\n{"text": "two\\nlines"}\n')
    output = tmp_path / "scales.json"
    output.write_text(json.dumps({"other": {"final_norm_head": [], "scales": {}}}))
    seen = {}
    config = {**PINNED, "num_hidden_layers": 2}

    def fake(model_dir, lines, max_tokens):
        seen.update(lines=lines, max_tokens=max_tokens)
        amax = {"layer.1.experts.gate_up": 448.0, "layer.1.experts.down": 896.0}
        return amax, {1: [1, 1]}, config, np.ones(8)

    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", fake)
    arguments = ["--model-dir", str(tmp_path), "--texts", str(texts)]
    arguments += ["--max-tokens", "64", "--output", str(output)]
    assert calibrate_fp8_scales.main(arguments) == 0
    assert seen == {"lines": ["one", "two\nlines"], "max_tokens": 64}
    table = json.loads(output.read_text())
    assert set(table) == {"other", "llada2_moe-h2048-l2-e256-i512"}
    assert table["llada2_moe-h2048-l2-e256-i512"]["scales"] == {
        "layer.1.experts.gate_up": 1.0,
        "layer.1.experts.down": 2.0,
    }


def test_quantization_profiles(tmp_path):
    from families.llada2_moe.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "llada2_moe", "text_continuation", "bf16"
    )
    for update in ({"quantization": "nvfp4"}, {"quantization": "fp8", "precision": "fp32"}):
        with pytest.raises(NotImplementedError, match="fp8 with precision bf16"):
            build(replace(request, **update), None)


TINY = dict(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    partial_rotary_factor=0.5,
    rope_theta=600000,
    num_experts=8,
    num_experts_per_tok=2,
    n_group=2,
    topk_group=1,
    num_shared_experts=1,
    moe_intermediate_size=16,
    intermediate_size=48,
    first_k_dense_replace=1,
    routed_scaling_factor=2.5,
    use_bias=False,
    use_qkv_bias=False,
    use_qk_norm=True,
    rms_norm_eps=1e-6,
)


def _tiny_weights(c, rng):
    def linear(out, inp):
        return (rng.normal(size=(out, inp)) / np.sqrt(inp)).astype(np.float32)

    hidden, dim, experts = c["hidden_size"], c["head_dim"], c["num_experts"]
    heads, kv, inner = (
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["moe_intermediate_size"],
    )
    weights = {}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        for name, size in (
            ("input_layernorm", hidden),
            ("post_attention_layernorm", hidden),
            ("attention.query_layernorm", dim),
            ("attention.key_layernorm", dim),
        ):
            weights[p + name + ".weight"] = (1 + 0.1 * rng.normal(size=size)).astype(np.float32)
        weights[p + "attention.query_key_value.weight"] = linear((heads + 2 * kv) * dim, hidden)
        weights[p + "attention.dense.weight"] = linear(hidden, heads * dim)
        mlps = [("mlp.", c["intermediate_size"])]
        if layer >= c["first_k_dense_replace"]:
            weights[p + "mlp.gate.weight"] = linear(experts, hidden)
            weights[p + "mlp.gate.expert_bias"] = (0.01 * rng.normal(size=experts)).astype(
                np.float32
            )
            mlps = [(f"mlp.experts.{i}.", inner) for i in range(experts)]
            mlps.append(("mlp.shared_experts.", inner))
        for stem, size in mlps:
            weights[p + stem + "gate_proj.weight"] = linear(size, hidden)
            weights[p + stem + "up_proj.weight"] = linear(size, hidden)
            weights[p + stem + "down_proj.weight"] = linear(hidden, size)
    return weights


def _run(plan, hidden):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    length = hidden.shape[1]
    index = torch.arange(length, device="cuda")
    tensors = dict(
        hidden=hidden.cuda().contiguous(),
        positions=index.to(torch.int32)[None],
        attention_bias=((index[:, None] // 8) >= (index[None, :] // 8)).float()[None, None],
    )
    for name, value in tensors.items():
        assert context.set_input_shape(name, tuple(value.shape))
        assert context.set_tensor_address(name, value.data_ptr())
    output = torch.empty(tuple(context.get_tensor_shape("next_hidden")), device="cuda")
    assert context.set_tensor_address("next_hidden", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output.cpu()


def test_tiny_fp8_engine_tracks_the_bf16_engine(tmp_path):
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.llada2_moe.model import compile_full_decoder

    c = dict(TINY)
    weights = _tiny_weights(c, np.random.default_rng(3))
    norm = np.ones(8, np.float32)
    scales = {"layer.1.experts.gate_up": 8 / FP8_E4M3_MAX, "layer.1.experts.down": 16 / 448}
    path = tmp_path / "scales.json"
    path.write_text(
        json.dumps({scale_key(c): {"final_norm_head": final_norm_head(norm), "scales": scales}})
    )

    def load_layer(layer):
        return {k: v for k, v in weights.items() if k.startswith(f"model.layers.{layer}.")}

    quant = experts_fp8(c, norm, path)
    hidden = torch.randn(1, 16, c["hidden_size"])
    reference = _run(compile_full_decoder(c, load_layer, capacity=24, work=trt.bfloat16), hidden)
    plan = compile_full_decoder(c, load_layer, capacity=24, work=trt.bfloat16, quant=quant)
    # The FP8 expert stacks (gate, up, down) and the scales stay alive with the context.
    assert sum(isinstance(a, np.ndarray) and a.dtype == np.uint8 for a in quant.keep_alive) == 3
    actual = _run(plan, hidden)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(1), reference.flatten(1))
    assert cosine.min() > 0.99
    assert not torch.equal(actual, reference)
    inspector = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    information = inspector.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "FP8" in information.upper() or "E4M3" in information.upper()
