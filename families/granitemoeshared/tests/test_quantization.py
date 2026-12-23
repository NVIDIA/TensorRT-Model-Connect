# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GraniteMoEShared decoder: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

from families.granitemoeshared import calibrate_scales, quantization
from families.granitemoeshared.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    RECIPE,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    quantized_name,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "granitemoeshared-h1536-l40-e62-i512-s1024"
STEMS = tuple(stem for _, stem in PROJECTIONS)
GRANITE = SimpleNamespace(
    hidden_size=1536,
    num_hidden_layers=40,
    num_local_experts=62,
    intermediate_size=512,
    shared_intermediate_size=1024,
)
# The packed expert down projection of layer 8 sees inputs above 20x the median.
OUTLIERS = ["layer.8.w_expert_out"]


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(1536, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    rng = np.random.default_rng(0)
    for shape in ((32, 48), (3, 8, 16)):
        weight = rng.standard_normal(shape).astype(np.float32)
        packed, scale = quantize_fp8_weight(weight)
        assert packed.dtype == np.uint8 and packed.shape == weight.shape
        assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
        np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((2, 4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_builder_keys_map_to_scale_names():
    assert quantized_name("layer.7.expert_in") == "layer.7.w_expert_in"
    assert quantized_name("layer.39.expert_out") == "layer.39.w_expert_out"
    assert quantized_name("layer.2.shared_in") == "layer.2.w_shared_in"
    assert quantized_name("layer.0.q_proj") == "layer.0.w_q"
    for key in ("layer.0.router", "layer.0.input_norm", "embed"):
        assert quantized_name(key) is None
    assert RECIPE == ("w_expert_in", "w_expert_out")


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_product_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(GRANITE)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(40) for stem in STEMS}
    assert [name for name, value in entry.items() if value is None] == OUTLIERS
    for stem in STEMS:
        kind = [v for name, v in entry.items() if name.endswith("." + stem) and v is not None]
        assert all(np.isfinite(value) and value > 0 for value in kind)
        assert max(kind) < 20 * statistics.median(kind)


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_expert_out"] = 21.0
    scales["layer.2.w_expert_in"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_expert_out"] is None
    assert kept["layer.2.w_expert_in"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_and_samples():
    assert (
        calibrate_scales.scale_name("model.layers.3.block_sparse_moe.output_linear")
        == "layer.3.w_expert_out"
    )
    assert (
        calibrate_scales.scale_name("model.layers.12.block_sparse_moe.input_linear")
        == "layer.12.w_expert_in"
    )
    assert (
        calibrate_scales.scale_name("model.layers.7.shared_mlp.output_linear")
        == "layer.7.w_shared_out"
    )
    assert calibrate_scales.scale_name("model.layers.12.self_attn.o_proj") == "layer.12.w_o"
    for name in (
        "model.layers.3.block_sparse_moe.router.layer",
        "model.layers.3.self_attn.q_proj.weight",
        "lm_head",
        "model.embed_tokens",
    ):
        assert calibrate_scales.scale_name(name) is None

    class Tokenizer:
        def apply_chat_template(self, turns, tokenize):
            assert tokenize is False
            return "|".join(f"{turn['role']}:{turn['content']}" for turn in turns)

    assert calibrate_scales.render(Tokenizer(), {"text": "plain"}) == "plain"
    sample = {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "a"}]}
    assert calibrate_scales.render(Tokenizer(), sample) == "user:Continue.|assistant:a"


def test_fp8_recipe_quantizes_every_routed_expert_product_except_the_outliers():
    recipe = decoder_quantization(GRANITE, _norm(), "fp8")
    expected = {
        name: value
        for name, value in SCALES[KEY]["scales"].items()
        if value is not None and name.rsplit(".", 1)[1] in RECIPE
    }
    assert recipe.input_scales == expected
    assert len(expected) == 2 * 40 - len(OUTLIERS)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_expert_in"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_expert_in": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_expert_in": float("inf")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_expert_in": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_expert_in": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda cfg, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(GRANITE, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = SimpleNamespace(**{**vars(GRANITE), "shared_intermediate_size": 512})
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[2] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(GRANITE, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(GRANITE, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Config:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    config = Config()
    QuantContext({}).configure(config)
    assert config.build_route == route
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization"),
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "fp32"}, "bf16"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    from families.granitemoeshared.model import build
    from tensorrt_model_connect import BuildRequest

    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "granitemoeshared",
            "task": "text_continuation",
            "precision": "bf16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


def test_quantized_checkpoint_tensors_are_listed(tmp_path):
    from safetensors.numpy import save_file

    from families.granitemoeshared.checkpoint import quantized_tensors

    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": np.ones((2, 2), np.float32),
            "model.layers.0.self_attn.q_proj.weight_scale": np.ones(1, np.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    assert quantized_tensors(tmp_path) == ["model.layers.0.self_attn.q_proj.weight_scale"]


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_weights_and_tracks_bf16(monkeypatch, tmp_path):
    import ml_dtypes
    from safetensors.numpy import save_file
    import torch
    import tensorrt as trt

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.granitemoeshared.checkpoint import BF16, GraniteMoeSharedWeights, expected_tensors
    from families.granitemoeshared.config import load_config
    from families.granitemoeshared.model import _build_plan

    from .test_checkpoint import CONFIG

    raw = CONFIG | {
        "hidden_size": 64,
        "intermediate_size": 32,
        "shared_intermediate_size": 48,
        "num_local_experts": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    cfg = load_config(tmp_path)
    rng = np.random.default_rng(0)
    tensors = {}
    for name, shape in expected_tensors(cfg).items():
        if len(shape) == 1:
            value = np.ones(shape, np.float32)
        else:
            value = rng.standard_normal(shape) / np.sqrt(shape[-1])
        tensors[name] = value.astype(ml_dtypes.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weights = GraniteMoeSharedWeights(tmp_path, cfg, BF16)
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_expert_out"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda c, norm: scales)
    recipe = decoder_quantization(cfg, weights.tensors["final_norm"], "fp8")
    assert len(recipe.input_scales) == 3
    cache, rows = 16, 3
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    mask = torch.full((rows, cache + rows), -1e4, device="cuda")
    mask[:, cache:] = torch.triu(torch.full((rows, rows), -1e4, device="cuda"), 1)
    inputs = {
        "token_id": torch.tensor([5, 17, 3], dtype=torch.int32, device="cuda"),
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": mask,
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(
                cache, cfg.kv_width, dtype=torch.float32, device="cuda"
            )
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        plan, _ = _build_plan(cfg, weights, cache, False, quant)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        stream = torch.cuda.current_stream()
        context.set_optimization_profile_async(0, stream.cuda_stream)
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                outputs[key] = torch.empty(
                    tuple(context.get_tensor_shape(key)), dtype=torch.float32, device="cuda"
                )
                context.set_tensor_address(key, outputs[key].data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = outputs["logits"].reshape(-1)
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)
