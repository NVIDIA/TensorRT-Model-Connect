# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MOSS-Image DiT FP8: recipe, packaged scales, weight quantization, graph selection, rejected configs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ml_dtypes")

from families.moss_image import calibrate_scales  # noqa: E402
from families.moss_image import quantization as q  # noqa: E402
from tools.variant_coverage import covers_variant  # noqa: E402

from families.moss_image.checkpoint import (  # noqa: E402
    DIT_DIM,
    DIT_FFN_DIM,
    DIT_NUM_LAYERS,
    LATENT_CHANNELS,
)


class _Weights:
    """Stand-in for ``ComponentWeights``: ``files`` lists the names, ``get`` returns arrays."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.files = dict.fromkeys(arrays)

    def get(self, name: str, shape, *, expected_dtype=None):
        value = self.arrays[name]
        assert tuple(value.shape) == tuple(shape)
        return value


def _checkpoint(extra: dict | None = None) -> _Weights:
    arrays = {
        "video_embedder.weight": np.full((DIT_DIM, LATENT_CHANNELS), 0.5, np.float32),
        "final_linear_video.weight": np.full((LATENT_CHANNELS, DIT_DIM), 0.25, np.float32),
    }
    arrays.update(extra or {})
    return _Weights(arrays)


def _scales(value: float = 0.01) -> dict[str, float]:
    return dict.fromkeys(q.projection_names(DIT_NUM_LAYERS), value)


def test_fp8_recipe_is_the_feed_forward_of_every_block() -> None:
    names = q.projection_names(DIT_NUM_LAYERS)
    assert len(names) == DIT_NUM_LAYERS * 2
    assert names[:2] == ("layers.0.proj.ffn_up_gate", "layers.0.proj.ffn_down")
    assert names[-1] == f"layers.{DIT_NUM_LAYERS - 1}.proj.ffn_down"
    assert {q.projection_kind(name) for name in names} == set(q.BLOCK_STEMS)


def test_quantized_projections_follow_the_recipe() -> None:
    scales = _scales()
    scales["layers.3.proj.ffn_down"] = None
    result = q.quantized_projections("fp8", _checkpoint(), scales)
    assert "layers.3.proj.ffn_down" not in result
    assert len(result) == len(scales) - 1
    for name, (fmt, scale) in result.items():
        assert fmt == "fp8"
        assert scale == 0.01


def test_unknown_quantization_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        q.quantized_projections("int8", _checkpoint(), _scales())


@pytest.mark.parametrize("suffix", ["weight_scale", "weight_scale_2", "input_scale"])
def test_an_already_quantized_checkpoint_is_refused(suffix: str) -> None:
    weights = _checkpoint({f"layers.0.proj.ffn_down.{suffix}": np.ones((1,), np.float32)})
    with pytest.raises(ValueError, match="already quantized"):
        q.quantized_projections("fp8", weights, _scales())


def test_packaged_scales_cover_the_moss_image_sft_recipe() -> None:
    payload = json.loads(q.SCALES_PATH.read_text(encoding="utf-8"))
    assert payload["model"] == q.model_key(DIT_DIM, DIT_NUM_LAYERS, DIT_FFN_DIM)
    assert len(payload["weight_abs_sums"]) == 2
    scales = q.validated_scales(payload["scales"], DIT_NUM_LAYERS)
    assert set(scales) == set(q.projection_names(DIT_NUM_LAYERS))
    assert all(value is None or 0 < value < 1 for value in scales.values())


def test_packaged_scales_load_for_the_matching_checkpoint(monkeypatch) -> None:
    payload = json.loads(q.SCALES_PATH.read_text(encoding="utf-8"))
    monkeypatch.setattr(q, "weight_sums", lambda weights: list(payload["weight_abs_sums"]))
    assert q.load_scales(_checkpoint()) == q.validated_scales(payload["scales"], DIT_NUM_LAYERS)


def test_scales_of_another_checkpoint_are_refused(tmp_path: Path) -> None:
    weights = _checkpoint()
    sums = q.weight_sums(weights)
    assert sums == [0.5 * DIT_DIM * LATENT_CHANNELS, 0.25 * DIT_DIM * LATENT_CHANNELS]
    path = tmp_path / "scales.json"
    payload = {
        "model": q.model_key(DIT_DIM, DIT_NUM_LAYERS, DIT_FFN_DIM),
        "weight_abs_sums": sums,
        "scales": _scales(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert q.load_scales(weights, path) == _scales()
    payload["weight_abs_sums"] = [sums[0] + 1.0, sums[1]]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrate_scales.py"):
        q.load_scales(weights, path)
    payload["weight_abs_sums"] = sums
    payload["model"] = q.model_key(DIT_DIM, DIT_NUM_LAYERS + 1, DIT_FFN_DIM)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no MOSS-Image activation scales"):
        q.load_scales(weights, path)


def test_scales_must_cover_exactly_the_recipe() -> None:
    scales = _scales()
    del scales["layers.0.proj.ffn_up_gate"]
    with pytest.raises(ValueError, match="missing"):
        q.validated_scales(scales, DIT_NUM_LAYERS)
    scales = _scales()
    scales["layers.0.proj.o"] = 0.01
    with pytest.raises(ValueError, match="unexpected"):
        q.validated_scales(scales, DIT_NUM_LAYERS)


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan, True, "0.1"])
def test_scales_must_be_positive_finite_numbers(value) -> None:
    scales = _scales()
    scales["layers.1.proj.ffn_down"] = value
    with pytest.raises(ValueError, match="positive and finite"):
        q.validated_scales(scales, DIT_NUM_LAYERS)


def test_calibration_keeps_outliers_bf16() -> None:
    amax = dict.fromkeys(q.projection_names(DIT_NUM_LAYERS), 4.48)
    amax["layers.5.proj.ffn_down"] = 4.48 * 21
    amax["layers.6.proj.ffn_up_gate"] = 0.0
    scales = calibrate_scales.scales_from_amax(amax)
    assert scales["layers.5.proj.ffn_down"] is None
    assert scales["layers.6.proj.ffn_up_gate"] is None
    assert scales["layers.7.proj.ffn_down"] == pytest.approx(0.01)


def test_calibration_cli_requires_an_output() -> None:
    with pytest.raises(SystemExit):
        calibrate_scales.main(["model", "prompts.txt"])


def test_fp8_weight_scale_is_amax_over_448() -> None:
    import ml_dtypes

    weight = np.array([[0.5, -2.0], [1.0, 0.25]], dtype=np.float32)
    data, scale = q.fp8_weight(weight)
    assert scale == pytest.approx(2.0 / 448)
    assert data.dtype == ml_dtypes.float8_e4m3fn
    assert float(np.abs(data.astype(np.float32)).max()) == 448.0
    with pytest.raises(ValueError, match="positive finite"):
        q.fp8_weight(np.zeros((2, 2), np.float32))


def test_build_rejects_unknown_quantization(tmp_path: Path) -> None:
    from families.moss_image.model import build
    from tensorrt_model_connect.build import BuildRequest

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="moss_image",
        task="text_to_image",
        precision="bf16",
        quantization="int8",
    )
    with pytest.raises(ValueError, match="supports quantization none, fp8"):
        build(request, writer=None)


def test_build_quantizes_the_transformer_only(monkeypatch, tmp_path: Path) -> None:
    from families.moss_image import model
    from tensorrt_model_connect.build import BuildRequest

    calls = []
    monkeypatch.setattr(model, "validate_snapshot", lambda root: b"{}")
    monkeypatch.setattr(model, "ComponentWeights", lambda stack, root, component: _checkpoint())
    monkeypatch.setattr(q, "load_scales", lambda weights: _scales())
    monkeypatch.setattr(
        model,
        "_write_engine",
        lambda *args, **kwargs: calls.append((args[2], kwargs["quantization"])),
    )

    class _Writer:
        def set_header(self, **kwargs):
            pass

        def add_bytes(self, name, data):
            pass

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="moss_image",
        task="text_to_image",
        precision="bf16",
        quantization="fp8",
    )
    model.build(request, _Writer())
    assert calls == [("text_encoder", "none"), ("transformer", "fp8"), ("vae", "none")]


def _run_projection(spec, x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    import ml_dtypes
    import tensorrt as trt
    import torch

    from families.moss_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16", {"p": spec} if spec else None)
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    rows, width = x.shape[1], x.shape[2]
    tensor = network.add_input("x", trt.float32, (1, -1, width))
    profile.set_shape("x", (1, 1, width), (1, rows, width), (1, 2 * rows, width))
    config.add_optimization_profile(profile)
    weights = _Weights({"p.weight": weight.astype(ml_dtypes.bfloat16)})
    graph.output(
        graph.project(graph.cast(tensor, trt.bfloat16), weights, "p", weight.shape[0]), "y"
    )
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(x).cuda()
    context.set_input_shape("x", tuple(x.shape))
    context.set_tensor_address("x", source.data_ptr())
    out = torch.empty((1, rows, weight.shape[0]), dtype=torch.float32, device="cuda")
    context.set_tensor_address("y", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="bf16")
@covers_variant(precision="bf16", quantization="fp8")
def test_quantized_projection_runs_close_to_bf16() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 37, 128)).astype(np.float32)
    weight = (rng.standard_normal((64, 128)) / 8).astype(np.float32)
    reference = _run_projection(None, x, weight)
    actual = _run_projection(("fp8", float(np.abs(x).max()) / q.FP8_E4M3_MAX), x, weight)
    assert np.isfinite(actual).all()
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    assert error < 0.05, error


def test_quantized_projection_must_not_have_a_bias() -> None:
    from families.moss_image.graph import Graph

    class _Network:
        pass

    graph = Graph(_Network(), "bf16", {"p": ("fp8", 0.01)})
    weights = _Weights({"p.weight": np.ones((4, 4), np.float32)})

    class _Tensor:
        shape = (1, -1, 4)

    with pytest.raises(ValueError, match="must not have a bias"):
        graph.project(_Tensor(), weights, "p", 4, bias=True)
