# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of VibeVoice-1.5B: recipe, scales, rejected inputs, tiny engines."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ml_dtypes")
pytest.importorskip("safetensors")
pytest.importorskip("tensorrt")

from families.vibevoice import calibrate_scales, quantization  # noqa: E402
from families.vibevoice.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    HEAD_PROJECTIONS,
    LM_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    final_norm_head,
    model_quantization,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "vibevoice-h1536-l28-i8960-hl4-hi4608"
CONFIG = SimpleNamespace(
    hidden_size=1536,
    num_layers=28,
    intermediate_size=8960,
    head_layers=4,
    head_intermediate_size=4608,
)


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(1536, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_a_shared_amax_sets_the_scale_and_never_clips():
    weight = np.full((4, 16), 0.5, np.float32)
    assert quantize_fp8_weight(weight, 2.0)[1] == pytest.approx(2.0 / 448)
    # An amax below the weight's own would clip it; the weight's own is used.
    assert quantize_fp8_weight(weight, 0.1)[1] == pytest.approx(0.5 / 448)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_released_model():
    assert list(SCALES) == [KEY] == [scale_key(CONFIG)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == set(projection_names(CONFIG))
    assert len(entry) == 28 * len(LM_PROJECTIONS) + 4 * len(HEAD_PROJECTIONS)
    for part, projections in (("lm", LM_PROJECTIONS), ("head", HEAD_PROJECTIONS)):
        for _, stem in projections:
            kind = [
                value
                for name, value in entry.items()
                if name.startswith(part + ".") and name.endswith("." + stem)
            ]
            kept = [value for value in kind if value is not None]
            assert all(np.isfinite(value) and value > 0 for value in kept)
            assert max(kept) < 20 * statistics.median(kept)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {name: 1.0 for name in projection_names(SimpleNamespace(num_layers=4, head_layers=2))}
    scales["lm.3.w_down"] = 21.0
    scales["lm.2.w_q"] = 19.0
    # Another part is another kind: the head's down projections have their own median.
    for layer in range(2):
        scales[f"head.{layer}.w_down"] = 30.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["lm.3.w_down"] is None
    assert kept["lm.2.w_q"] == 19.0
    assert kept["head.1.w_down"] == 30.0
    assert sum(value is None for value in kept.values()) == 1


def test_module_names_map_to_scale_names():
    assert calibrate_scales.projection_name("model.language_model.layers.3.mlp.down_proj") == (
        "lm.3.w_down"
    )
    assert calibrate_scales.projection_name("model.language_model.layers.12.self_attn.k_proj") == (
        "lm.12.w_k"
    )
    assert calibrate_scales.projection_name("model.diffusion_head.layers.2.ffn.up_proj") == (
        "head.2.w_up"
    )
    for module in (
        "model.language_model.layers.3.mlp",
        "lm_head",
        "model.acoustic_connector.fc1",
        "model.diffusion_head.layers.2.linear",
        "model.diffusion_head.cond_proj",
        "model.diffusion_head.final_layer.linear_2",
        "xmodel.language_model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(module) is None


def test_calibration_scripts_need_a_text_and_an_integer_seed(tmp_path):
    path = tmp_path / "scripts.jsonl"
    path.write_text(
        '{"text": "Hello.", "seed": 1}\n\n'
        '{"text": "Hi.", "seed": 2, "voice_text": "Voice.", "voice_seed": 3}\n'
    )
    assert [item["seed"] for item in calibrate_scales.read_scripts(path)] == [1, 2]
    for bad in ('{"text": "Hello."}', '{"text": 3, "seed": 1}', '{"text": "a", "seed": "1"}', ""):
        path.write_text(bad)
        with pytest.raises(ValueError):
            calibrate_scales.read_scripts(path)


def test_fp8_recipe_quantizes_the_language_model_and_the_head_ffn():
    recipe = model_quantization(CONFIG, _norm(), "fp8")
    expected = {k: v for k, v in SCALES[KEY]["scales"].items() if v is not None}
    assert recipe.input_scales == expected
    assert all(recipe.quantized(name) for name in expected)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("lm.3.w_q"), "no entry"),
        (lambda entry: entry.pop("head.1.w_down"), "no entry"),
        (lambda entry: entry.update({"lm.3.w_q": 0.0}), "positive"),
        (lambda entry: entry.update({"lm.3.w_q": float("nan")}), "positive"),
        (lambda entry: entry.update({"lm.3.w_q": True}), "positive"),
        (lambda entry: entry.update({"lm.3.w_q": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(
            quantization, "load_activation_scales", lambda cfg, norm, path=None: entry
        )
        with pytest.raises(ValueError, match=error):
            model_quantization(CONFIG, _norm(), "fp8")


def test_a_null_scale_keeps_that_projection_bf16(monkeypatch):
    entry = dict(SCALES[KEY]["scales"])
    entry["lm.5.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm, path=None: entry)
    recipe = model_quantization(CONFIG, _norm(), "fp8")
    assert not recipe.quantized("lm.5.w_down") and recipe.quantized("lm.5.w_up")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = SimpleNamespace(**{**vars(CONFIG), "num_layers": 24})
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        model_quantization(other, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[1] += 2**-6
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        model_quantization(CONFIG, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            model_quantization(CONFIG, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    import tensorrt as trt

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engines_have_fp8_layers_and_track_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.vibevoice import config as config_module
    from families.vibevoice.head_engine import build_head_engine
    from families.vibevoice.lm_engine import PREFILL_PROFILE, build_lm_engine
    from families.vibevoice.model import rope_inverse_frequencies
    from families.vibevoice.tests import reference
    from families.vibevoice.weights import Checkpoint

    root = reference.write_tiny_checkpoint(tmp_path, seed=11)
    cfg = config_module.load(root)
    weights = Checkpoint(root, cfg)
    recipe = QuantContext({name: 0.02 for name in projection_names(cfg)})
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.current_stream()
    generator = torch.Generator().manual_seed(4)
    embeds = torch.randn(1, 9, cfg.hidden_size, generator=generator).cuda().bfloat16()
    inverse = torch.from_numpy(rope_inverse_frequencies(cfg))
    angles = torch.arange(9, dtype=torch.float32)[:, None] * inverse[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    lm_inputs = {
        "inputs_embeds": embeds,
        "rope_cos": angles.cos().cuda(),
        "rope_sin": angles.sin().cuda(),
    }
    empty = torch.empty(1, 0, cfg.num_kv_heads, cfg.head_dim, dtype=torch.bfloat16, device="cuda")
    for layer in range(cfg.num_layers):
        lm_inputs[f"past_key_{layer}"] = empty
        lm_inputs[f"past_value_{layer}"] = empty
    head_inputs = {
        "noisy_latent": torch.randn(2, cfg.latent_size, generator=generator).cuda(),
        "timestep": torch.tensor([500.0, 500.0], device="cuda"),
        "condition": torch.randn(2, cfg.hidden_size, generator=generator).cuda().bfloat16(),
    }
    placeholder = torch.zeros(16, device="cuda")
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}

    def run(plan, inputs, output):
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        context.set_optimization_profile_async(PREFILL_PROFILE, stream.cuda_stream)
        for name, tensor in inputs.items():
            context.set_input_shape(name, tuple(tensor.shape))
            address = tensor.data_ptr() if tensor.numel() else placeholder.data_ptr()
            context.set_tensor_address(name, address)
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(context.get_tensor_shape(name)),
                    dtype=dtypes[engine.get_tensor_dtype(name)],
                    device="cuda",
                )
                context.set_tensor_address(name, outputs[name].data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        return outputs[output].float().reshape(-1), "fp8" in info or "e4m3" in info

    results = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        lm_plan = build_lm_engine(
            weights,
            cfg,
            dtype=trt.bfloat16,
            capacity=64,
            prefill_chunk=16,
            control_token_ids=[151643, 151652, 151653, 151654],
            quant=quant,
        )
        head_plan = build_head_engine(weights, cfg, dtype=trt.bfloat16, quant=quant)
        results[name] = (run(lm_plan, lm_inputs, "hidden"), run(head_plan, head_inputs, "velocity"))
    for index, what in enumerate(("language model", "diffusion head")):
        (bf16, bf16_fp8), (fp8, fp8_fp8) = results["bf16"][index], results["fp8"][index]
        assert not bf16_fp8 and fp8_fp8, what
        assert torch.isfinite(fp8).all(), what
        cosine = torch.nn.functional.cosine_similarity(fp8, bf16, dim=0)
        assert cosine > 0.95, (what, float(cosine))
