# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Video-LLaVA decoder: recipe, scales, tiny engines."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest

from families.video_llava import calibrate_scales, quantization
from families.video_llava.checkpoint import BF16, LM_HEAD, TEXT
from families.video_llava.config import TextConfig
from families.video_llava.model import build
from families.video_llava.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
    scale_name,
)
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "video_llava-h4096-l32-i11008"
TEXT_7B = TextConfig(4096, 11008, 32, 32, 32, 32064, 4096, 1e-5, 10000.0)
STEMS = tuple(stem for _, stem in PROJECTIONS)
# The down projections of layers 1 and 30 see the massive activations (31x and 46x the median).
OUTLIERS = ["layer.1.w_down", "layer.30.w_down"]


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float32)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm.astype(BF16)


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    for source in (weight, weight.astype(BF16)):
        expected = source.astype(np.float32)
        packed, scale = quantize_fp8_weight(source)
        assert packed.dtype == np.uint8 and packed.shape == weight.shape
        assert scale == pytest.approx(float(np.abs(expected).max()) / 448)
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        np.testing.assert_allclose(restored, expected, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_nonfinite_weights_are_rejected():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(TEXT_7B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(32) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    assert sorted(name for name, value in entry.items() if value is None) == OUTLIERS


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_o"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None and kept["layer.2.w_o"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_projection_names_match_the_checkpoint_and_calibration_layouts():
    assert scale_name("language_model.model.layers.3.mlp.down_proj") == "layer.3.w_down"
    assert scale_name("language_model.model.layers.12.self_attn.o_proj") == "layer.12.w_o"
    for name in (
        "image_tower.vision_model.encoder.layers.3.mlp.fc1",
        "video_tower.vision_model.encoder.layers.3.self_attn.q_proj",
        "multi_modal_projector.linear_1",
        "language_model.lm_head",
    ):
        assert scale_name(name) is None
        assert calibrate_scales.projection_name(name) is None
    for name in (
        "language_model.model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name) == "layer.3.w_down"
    assert calibrate_scales.projection_name("model.language_model.layers.3.mlp.up_proj.x") is None


def test_recipe_quantizes_every_projection_except_o_proj_and_the_outliers():
    recipe = decoder_quantization(TEXT_7B, _norm(), "fp8")
    assert len(recipe.input_scales) == 6 * 32 - len(OUTLIERS)
    assert not any(name.endswith("self_attn.o_proj") for name in recipe.input_scales)
    for name, value in recipe.input_scales.items():
        assert SCALES[KEY]["scales"][scale_name(name)] == value
    for stem in set(STEMS) - {"w_o"}:
        kind = [v for name, v in recipe.input_scales.items() if scale_name(name).endswith(stem)]
        assert max(kind) < 20 * statistics.median(kind)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for stem in ("w_up", "w_o"):
        name = f"layer.3.{stem}"
        for broken, error in (
            (lambda entry: entry.pop(name), "no entry"),
            (lambda entry: entry.update({name: 0.0}), "positive"),
            (lambda entry: entry.update({name: float("nan")}), "positive"),
            (lambda entry: entry.update({name: True}), "positive"),
            (lambda entry: entry.update({name: "0.1"}), "positive"),
        ):
            entry = dict(SCALES[KEY]["scales"])
            broken(entry)
            monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
            with pytest.raises(ValueError, match=error):
                decoder_quantization(TEXT_7B, _norm(), "fp8")


def test_other_configs_other_checkpoints_and_other_formats_are_rejected():
    other = TextConfig(4096, 11008, 32, 32, 40, 32064, 4096, 1e-5, 10000.0)
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 0.0625
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(TEXT_7B, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(TEXT_7B, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Options:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    options = Options()
    QuantContext({}).configure(options)
    assert options.build_route == route
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization none or fp8"),
        ({"quantization": "nvfp4"}, "quantization none or fp8"),
        ({"quantization": "fp8", "precision": "fp16"}, "quantization none or fp8"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "video_llava",
            "task": "images_text_to_text",
            "precision": "bf16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


def _tiny_decoder():
    # One layer: TensorRT 11.5 fails to build this decoder with 2 to 32 small layers
    # ("Error while verifying IR"); the 32-layer 7B decoder builds.
    text = TextConfig(64, 96, 4, 4, 1, 48, 256, 1e-5, 10000.0)
    rng = np.random.default_rng(0)

    def tensor(*shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(BF16)

    weights = {f"{TEXT}.norm.weight": np.ones(64, BF16), f"{LM_HEAD}.weight": tensor(48, 64)}
    for layer in range(text.num_hidden_layers):
        prefix = f"{TEXT}.layers.{layer}"
        weights[f"{prefix}.input_layernorm.weight"] = np.ones(64, BF16)
        weights[f"{prefix}.post_attention_layernorm.weight"] = np.ones(64, BF16)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{prefix}.self_attn.{name}.weight"] = tensor(64, 64)
        weights[f"{prefix}.mlp.gate_proj.weight"] = tensor(96, 64)
        weights[f"{prefix}.mlp.up_proj.weight"] = tensor(96, 64)
        weights[f"{prefix}.mlp.down_proj.weight"] = tensor(64, 96)
    return SimpleNamespace(text=text), weights


def _run_decoder(plan, rows, capacity):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    generator = torch.Generator().manual_seed(1)
    mask = torch.full((rows, capacity + rows), float("-inf"))
    mask[:, capacity:] = torch.triu(torch.full((rows, rows), float("-inf")), 1)
    inputs = {
        "inputs_embeds": torch.randn(rows, 64, generator=generator),
        "position_id": torch.arange(rows, dtype=torch.int32),
        "attention_mask": mask,
    }
    tensors, info = {}, []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            value = inputs.get(name)
            if value is None:  # an empty BF16 K/V cache
                value = torch.zeros(tuple(engine.get_tensor_shape(name)), dtype=torch.bfloat16)
            tensors[name] = value.cuda().contiguous()
            context.set_input_shape(name, tuple(tensors[name].shape))
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            dtype = (
                torch.float32 if engine.get_tensor_dtype(name) == trt.float32 else torch.bfloat16
            )
            tensors[name] = torch.empty(
                tuple(context.get_tensor_shape(name)), dtype=dtype, device="cuda"
            )
    for name, value in tensors.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    inspector = engine.create_engine_inspector()
    for index in range(engine.num_layers):
        info.append(inspector.get_layer_information(index, trt.LayerInformationFormat.JSON))
    return tensors["logits"].float().cpu(), "\n".join(info).lower()


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_has_fp8_gemms_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.video_llava.graph import build_decoder

    config, weights = _tiny_decoder()
    scales = {f"layer.0.{stem}": 0.01 for stem in STEMS}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: scales)
    recipe = decoder_quantization(config.text, weights[f"{TEXT}.norm.weight"], "fp8")
    assert len(recipe.input_scales) == 6
    reference, info = _run_decoder(build_decoder(config, weights, 32, 8, verbose=False), 8, 32)
    assert "fp8" not in info
    plan = build_decoder(config, weights, 32, 8, verbose=False, quant=recipe)
    actual, info = _run_decoder(plan, 8, 32)
    assert "fp8" in info
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual.reshape(-1), reference.reshape(-1), dim=0)
    assert cosine > 0.98, float(cosine)
