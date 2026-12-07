# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BigBird FP8 self-quantization: recipe, scale file, refusals and a tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.big_bird import calibrate_fp8_scales as calibration  # noqa: E402
from families.big_bird import quantization as Q  # noqa: E402

KEY = "big_bird-h768-l12-i3072-v50358"
CONFIG = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "intermediate_size": 3072,
    "vocab_size": 50358,
}


def _table(layers, value=0.5, **overrides):
    table = {Q.projection_name(i, p): value for i in range(layers) for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_scale_key_of_the_checkpoint():
    assert Q.scale_key(CONFIG) == KEY


def test_committed_scale_file_covers_every_projection():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY}
    entries = table[KEY]
    assert set(entries) == {Q.projection_name(i, p) for i in range(12) for p in Q.PROJECTIONS}
    assert all(isinstance(v, float) and 0 < v < 1 for v in entries.values())
    # query, key and value read one tensor, so the calibration gives them one scale.
    for i in range(12):
        assert len({entries[Q.projection_name(i, p)] for p in Q.GEMMS[0]}) == 1
    assert len(Q.gemm_input_scales(CONFIG, entries)) == 12 * len(Q.PROJECTIONS)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(CONFIG | {"num_hidden_layers": 2})


def test_fp8_weight_has_one_scale_per_output_channel():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((8, 32)).astype(np.float32)
    weight[3] *= 100
    weight[5] = 0
    packed, scale = Q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale.shape == (8,) and scale.dtype == np.float32
    np.testing.assert_allclose(scale[3], np.abs(weight[3]).max() / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    amax = np.abs(weight).max(axis=1, keepdims=True)
    assert (np.abs(restored - weight) <= amax / 16).all()
    assert (restored[5] == 0).all()
    with pytest.raises(ValueError):
        Q.quantize_fp8_weight(np.full((2, 4), np.nan, np.float32))
    with pytest.raises(ValueError):
        Q.quantize_fp8_weight(np.ones(4, np.float32))


def test_near_zero_channel_keeps_a_positive_weight_scale():
    weight = np.zeros((2, 16), np.float32)
    weight[0, 3] = 1e-30  # amax / 448 underflows to zero without the floor
    weight[1] = 1.0
    packed, scale = Q.quantize_fp8_weight(weight)
    assert scale[0] == np.float32(Q.WEIGHT_SCALE_FLOOR) and scale[1] == np.float32(1 / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    assert np.isfinite(restored).all() and (restored[0] == 0).all()


def test_gemm_scales_share_the_largest_value():
    table = _table(2, 0.25, **{"layer.1.attention.self.key": 0.5})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert set(scales) == set(table)
    assert {scales[f"layer.1.attention.self.{p}"] for p in ("query", "key", "value")} == {0.5}
    assert scales["layer.1.output.dense"] == 0.25


def test_null_scale_keeps_the_gemm_fp16():
    table = _table(2, **{"layer.1.attention.self.value": None, "layer.0.output.dense": None})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert "layer.1.attention.self.query" not in scales and "layer.0.output.dense" not in scales
    assert len(scales) == 2 * len(Q.PROJECTIONS) - 4


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layer.0.output.dense": 0.0}),
        _table(2, **{"layer.0.output.dense": float("nan")}),
        _table(2, **{"layer.0.output.dense": "0.5"}),
        _table(2, **{"layer.0.output.dense": True}),
        {k: v for k, v in _table(2).items() if k != "layer.1.attention.self.value"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales({"num_hidden_layers": 2}, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales({"num_hidden_layers": 1}, _table(1, None))


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["bert.encoder.layer.0.output.dense.weight"]
    Q.reject_quantized_checkpoint({}, tmp_path, plain)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain + ["bert.encoder.layer.0.input_scale"])
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {"quantization_config": {"quant_algo": "FP8"}}, tmp_path, plain
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain)


def _request(**update):
    values = dict(
        task="text_prediction_positions_to_token_scores",
        backend="trt",
        precision="fp16",
        quantization="fp8",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
    )
    values.update(update)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"quantization": "int4"}, NotImplementedError),
        ({"quantization": "nvfp4"}, NotImplementedError),
        ({"precision": "fp32"}, ValueError),
    ],
)
def test_build_refuses_unsupported_quantization_requests(update, error):
    pytest.importorskip("torch")
    from families.big_bird.model import build

    with pytest.raises(error, match="quantization"):
        build(_request(**update), None)


def test_build_engine_refuses_fp8_in_fp32():
    pytest.importorskip("tensorrt")
    from families.big_bird.model import build_engine

    with pytest.raises(ValueError, match="requires precision fp16"):
        build_engine({}, {}, 8, False, "fp32", {"layer.0.output.dense": 1.0})


def test_calibration_names_and_outliers():
    assert (
        calibration.module_projection("bert.encoder.layer.7.attention.self.key")
        == "layer.7.attention.self.key"
    )
    assert (
        calibration.module_projection("bert.encoder.layer.7.attention.output.dense")
        == "layer.7.attention.output.dense"
    )
    assert calibration.module_projection("bert.encoder.layer.7.output.dense") == (
        "layer.7.output.dense"
    )
    assert calibration.module_projection("bert.encoder.layer.7.output.LayerNorm") is None
    assert calibration.module_projection("cls.predictions.transform.dense") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"layer.{i}.output.dense": 1.0 for i in range(9)}
        | {"layer.9.output.dense": 30.0, "layer.0.intermediate.dense": 30.0}
    )
    assert excluded == ["layer.9.output.dense"] and len(kept) == 10


TINY = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "vocab_size": 96,
    "type_vocab_size": 2,
    "max_position_embeddings": 4096,
    "layer_norm_eps": 1e-12,
}


def _tiny_state():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(3)

    def w(*shape, scale=0.1):
        return scale * torch.randn(*shape, generator=generator)

    h, i = 64, 128
    state = {
        "bert.embeddings.word_embeddings.weight": w(96, h, scale=1.0),
        "bert.embeddings.token_type_embeddings.weight": w(2, h),
        "bert.embeddings.position_embeddings.weight": w(4096, h),
        "bert.embeddings.LayerNorm.weight": 1 + w(h),
        "bert.embeddings.LayerNorm.bias": w(h),
        "cls.predictions.transform.dense.weight": w(h, h),
        "cls.predictions.transform.dense.bias": w(h),
        "cls.predictions.transform.LayerNorm.weight": 1 + w(h),
        "cls.predictions.transform.LayerNorm.bias": w(h),
        "cls.predictions.bias": w(96),
    }
    for layer in range(2):
        p = f"bert.encoder.layer.{layer}"
        for name, shape in (
            ("attention.self.query", (h, h)),
            ("attention.self.key", (h, h)),
            ("attention.self.value", (h, h)),
            ("attention.output.dense", (h, h)),
            ("intermediate.dense", (i, h)),
            ("output.dense", (h, i)),
        ):
            state[f"{p}.{name}.weight"] = w(*shape)
            state[f"{p}.{name}.bias"] = w(shape[0])
        for norm in ("attention.output.LayerNorm", "output.LayerNorm"):
            state[f"{p}.{norm}.weight"] = 1 + w(h)
            state[f"{p}.{norm}.bias"] = w(h)
    return state


def _tiny_run(state, precision, fp8_scales):
    trt = pytest.importorskip("tensorrt")
    import torch

    from families.big_bird.model import build_engine

    length = 16
    plan = build_engine(state, TINY, 32, False, precision, fp8_scales)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    feeds = {
        "input_ids": torch.arange(length, dtype=torch.int32, device="cuda") * 5 % 96,
        "position_ids": torch.arange(length, dtype=torch.int32, device="cuda"),
        "segment_ids": torch.zeros(length, dtype=torch.int32, device="cuda"),
        "prediction_positions": torch.tensor([1, 7], dtype=torch.int32, device="cuda"),
        "attention_bias": torch.zeros((1, length, length), device="cuda"),
    }
    for name, tensor in feeds.items():
        context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    logits = torch.zeros((2, 96), device="cuda")
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.Stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return logits.cpu().numpy(), layers.lower()


def test_tiny_fp8_engine_matches_fp16():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 engines need an Ada, Hopper or Blackwell GPU")
    state = _tiny_state()
    scales = Q.gemm_input_scales(TINY, _table(2, 0.02))
    fp16, _ = _tiny_run(state, "fp16", None)
    fp8, layers = _tiny_run(state, "fp16", scales)
    assert np.isfinite(fp8).all()
    cosine = np.sum(fp16 * fp8, axis=1) / np.linalg.norm(fp16, axis=1) / np.linalg.norm(fp8, axis=1)
    assert cosine.min() > 0.99
    assert "fp8" in layers or "e4m3" in layers
