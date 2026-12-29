# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization tests for NeoMME (recipe, scale table, calibration tool)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from families.neomme import calibrate_fp8_scales
from families.neomme import quantization as qz
from families.neomme.config import NeoMMEModelConfig, RopeSpec

# NeoMME-260M, the qualified checkpoint.
_260M = {
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 17,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "vocab_size": 131072,
}


def _cfg(
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 64,
) -> NeoMMEModelConfig:
    return NeoMMEModelConfig(
        architectures=("NeoMMEModel",),
        has_mlm_head=True,
        tie_word_embeddings=True,
        vocab_size=vocab_size,
        embedding_rank=16,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="relu2",
        mlp_bias=False,
        attention_bias=False,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=64,
        norm_eps=1e-6,
        residual_multiplier=0.5,
        patch_size=4,
        patch_dim=48,
        layer_types=("full_attention",) * num_hidden_layers,
        sliding_windows=(None,) * num_hidden_layers,
        value_embedding_layers=(),
        rope_specs={"full_attention": RopeSpec(10_000.0, 1.0, head_dim)},
        pad_token_id=0,
        document_token_id=5,
        image_token_id=6,
    )


def _weights(cfg: NeoMMEModelConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim
    shapes = {
        "self_attn.q_proj": (q_width, cfg.hidden_size),
        "self_attn.k_proj": (kv_width, cfg.hidden_size),
        "self_attn.v_proj": (kv_width, cfg.hidden_size),
        "self_attn.output_projection.gate_proj": (q_width, cfg.hidden_size),
        "self_attn.output_projection.o_proj": (cfg.hidden_size, q_width),
        "mlp.up_proj": (cfg.intermediate_size, cfg.hidden_size),
        "mlp.down_proj": (cfg.hidden_size, cfg.intermediate_size),
    }
    return {
        f"layers.{layer}.{stem}.weight": rng.standard_normal(shape).astype(np.float32) * 0.1
        for layer in range(cfg.num_hidden_layers)
        for stem, shape in shapes.items()
    }


def _table(cfg: NeoMMEModelConfig, value: float | None = 0.01) -> dict[str, float | None]:
    return {name: value for name in qz.projections(cfg)}


def test_fp8_weight_scale_is_amax_over_448_and_round_trips() -> None:
    import ml_dtypes

    weight = np.array([[0.5, -2.24], [1.0, 0.0]], dtype=np.float32)
    packed, scale = qz.quantize_fp8_weight(weight)
    assert scale == pytest.approx(2.24 / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=2**-3, atol=1e-6)
    assert restored[0, 1] == pytest.approx(-2.24, rel=1e-6)


def test_fp8_weight_scale_has_a_floor_and_rejects_non_finite() -> None:
    packed, scale = qz.quantize_fp8_weight(np.zeros((2, 16), dtype=np.float32))
    assert scale == qz.WEIGHT_SCALE_FLOOR and not packed.any()
    with pytest.raises(ValueError, match="non-finite"):
        qz.quantize_fp8_weight(np.array([[np.inf, 1.0]], dtype=np.float32))


def test_every_recipe_projection_is_quantized_and_null_stays_unquantized() -> None:
    cfg = _cfg()
    table = _table(cfg)
    table["layers.1.mlp.down_proj"] = None
    ctx = qz.build_quant_context(_weights(cfg), cfg, "fp8", activation_scales=table)
    expected = set(qz.projections(cfg)) - {"layers.1.mlp.down_proj"}
    assert set(ctx.projections) == expected
    assert ctx.get("layers.1.mlp.down_proj") is None
    assert ctx.get("embed_tokens.embedding_projection") is None
    assert ctx.get("layers.0.self_attn.q_proj") is None
    assert ctx.get("layers.0.mlp.up_proj") is None
    proj = ctx.get("layers.0.mlp.down_proj")
    assert proj.input_scale == 0.01 and proj.packed.shape == (64, 128)
    assert len(qz.projections(cfg)) == cfg.num_hidden_layers * len(qz.LAYER_PROJECTIONS)


def test_missing_stale_and_invalid_scales_are_errors() -> None:
    cfg = _cfg()
    weights = _weights(cfg)
    missing = _table(cfg)
    del missing["layers.0.mlp.down_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        qz.build_quant_context(weights, cfg, "fp8", activation_scales=missing)
    stale = dict(_table(cfg), **{"layers.0.mlp.up_proj": 0.01})
    with pytest.raises(ValueError, match="1 entries without a projection"):
        qz.build_quant_context(weights, cfg, "fp8", activation_scales=stale)
    for bad in (0.0, -1.0, math.nan, math.inf, True, "0.1"):
        table = _table(cfg)
        table["layers.0.mlp.down_proj"] = bad
        with pytest.raises(ValueError, match="finite and positive"):
            qz.build_quant_context(weights, cfg, "fp8", activation_scales=table)
    with pytest.raises(RuntimeError, match="matched no projection"):
        qz.build_quant_context(weights, cfg, "fp8", activation_scales=_table(cfg, None))


def test_wrong_checkpoint_and_quantization_are_rejected() -> None:
    cfg = _cfg()
    weights = _weights(cfg)
    with pytest.raises(ValueError, match=r"\['fp8'\] or none"):
        qz.build_quant_context(weights, cfg, "nvfp4", activation_scales=_table(cfg))
    quantized = dict(weights, **{"layers.0.mlp.down_proj.weight_scale": np.ones(1)})
    with pytest.raises(ValueError, match="already quantized"):
        qz.build_quant_context(quantized, cfg, "fp8", activation_scales=_table(cfg))
    del weights["layers.1.mlp.down_proj.weight"]
    with pytest.raises(ValueError, match="no layers.1.mlp.down_proj.weight"):
        qz.build_quant_context(weights, cfg, "fp8", activation_scales=_table(cfg))


def test_unknown_model_config_and_missing_table_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"neomme-other": {}}), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        qz.load_activation_scales(_cfg(), path)
    with pytest.raises(RuntimeError, match="not found"):
        qz.load_activation_scales(_cfg(), tmp_path / "missing.json")


def test_committed_scales_cover_the_qualified_checkpoint() -> None:
    cfg = _cfg(**_260M)
    key = qz.scale_key(cfg)
    assert key == "neomme-h1024-l17-i3584-a16x4x64-v131072"
    table = qz.load_activation_scales(cfg)
    assert set(table) == set(qz.projections(cfg))
    values = [value for value in table.values() if value is not None]
    assert len(values) >= len(table) - 4
    assert all(math.isfinite(value) and value > 0 for value in values)
    # The build accepts the committed table as is.
    ctx = qz.build_quant_context(
        {f"{name}.weight": np.ones((16, 16), np.float32) for name in table}, cfg, "fp8"
    )
    assert len(ctx.projections) == len(values)


def test_calibration_tool_names_outliers_and_cli(monkeypatch, tmp_path: Path) -> None:
    name = calibrate_fp8_scales.projection_name
    assert name("model.layers.3.mlp.down_proj") == "layers.3.mlp.down_proj"
    assert name("model.layers.3.mlp.up_proj") is None
    assert name("model.layers.0.self_attn.output_projection.gate_proj") is None
    assert name("model.patch_embeddings.up_proj") is None
    assert name("model.layers.3.mlp.down_proj.input_quantizer") is None
    assert name("lm_head") is None

    scales = {f"layers.{i}.mlp.down_proj": 1.0 for i in range(5)}
    scales["layers.4.mlp.down_proj"] = 30.0
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["layers.4.mlp.down_proj"] is None
    assert marked["layers.3.mlp.down_proj"] == 1.0

    row = {"messages": [{"role": "user", "content": "-"}, {"role": "assistant", "content": "a"}]}
    assert calibrate_fp8_scales.prompt_text(row) == "a"

    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    argv = ["x", "calibrate", "--model-dir", "m", "--images", "i", "--prompts", "p.jsonl"]
    monkeypatch.setattr(sys, "argv", argv)
    calibrate_fp8_scales.main()
    assert calls == [(Path("m"), Path("i"), Path("p.jsonl"), 512, None)]


def _tiny_fp8_case(scale_mult: float = 1.0):
    """Tiny NeoMME, bf16-rounded weights, FP8 scales from max calibration hooks on one input."""
    import torch

    from families.neomme.tests.test_trt_precision import _tiny_configs

    ref, mc_cfg, state = _tiny_configs()
    state = {k: torch.from_numpy(v).to(torch.bfloat16).float().numpy() for k, v in state.items()}
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if name.removeprefix("model.") in state:
                param.copy_(torch.from_numpy(state[name.removeprefix("model.")]))
    ids = np.array([5, 6, 6, 6, 8, 6, 6, 8, 4, 10, 11, 12], dtype=np.int32)
    is_patch = np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0], dtype=np.int32)
    feed = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids),
        "position_ids": np.array(
            [[0, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 2, 3, 4, 4, 5, 6, 7]],
            dtype=np.int32,
        ),
        "is_patch": is_patch,
        "patch_index": np.where(is_patch > 0, np.cumsum(is_patch) - 1, 0).astype(np.int32),
        "pixel_values": np.random.default_rng(3).standard_normal((4, 48)).astype(np.float32),
        "selected_positions": np.array([8], dtype=np.int32),
    }
    amax: dict[str, float] = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].abs().max()))

        return hook

    hooks = [
        module.register_forward_pre_hook(record(calibrate_fp8_scales.projection_name(name)))
        for name, module in ref.named_modules()
        if calibrate_fp8_scales.projection_name(name)
    ]
    with torch.no_grad():
        out = ref(
            input_ids=torch.from_numpy(ids[None, :]).long(),
            attention_mask=torch.from_numpy(feed["attention_mask"][None, :]).long(),
            position_ids=torch.from_numpy(feed["position_ids"][:, None, :]).long(),
            pixel_values=torch.from_numpy(feed["pixel_values"]),
            output_hidden_states=True,
        )
    for hook in hooks:
        hook.remove()
    table = {name: value / qz.FP8_E4M3_MAX * scale_mult for name, value in amax.items()}
    assert set(table) == set(qz.projections(mc_cfg))
    return mc_cfg, state, table, feed, out.hidden_states[-1][0].numpy()


def _rel_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest.mark.trt
def test_fp8_engine_tracks_the_reference_and_broken_scales_do_not() -> None:
    pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from families.neomme.graph import serialize_neomme_engine
    from families.neomme.tests.test_trt_precision import _run_trt_plan

    def run(cfg, state, table):
        ctx = None
        if table is not None:
            ctx = qz.build_quant_context(state, cfg, "fp8", activation_scales=table)
        plan = serialize_neomme_engine(
            cfg, state, precision="bf16", max_sequence_length=32, max_patches=16, quant_ctx=ctx
        )
        return _run_trt_plan(plan, feed)["last_hidden_state"]

    cfg, state, table, feed, ref_hidden = _tiny_fp8_case()
    bf16 = run(cfg, state, None)
    fp8 = run(cfg, state, table)
    assert np.all(np.isfinite(fp8))
    fp8_err, bf16_err = _rel_l2(fp8, ref_hidden), _rel_l2(bf16, ref_hidden)
    assert bf16_err < 0.02
    assert fp8_err < 0.08, (fp8_err, bf16_err)
    # Activation scales x0.1 or x0.3 clip the large inputs: the output must be clearly wrong.
    for mult in (0.1, 0.3):
        broken = run(cfg, state, {name: value * mult for name, value in table.items()})
        assert _rel_l2(broken, ref_hidden) > 3 * fp8_err, (mult, fp8_err)

    with pytest.raises(ValueError, match="bf16 only"):
        serialize_neomme_engine(
            cfg,
            state,
            precision="fp16",
            max_sequence_length=32,
            max_patches=16,
            quant_ctx=qz.build_quant_context(state, cfg, "fp8", activation_scales=table),
        )
