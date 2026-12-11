# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jina embeddings v3 FP8 self-quantization: recipe, scale file, refusals, tiny engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.jina_embeddings_v3 import calibrate_fp8_scales as calibration  # noqa: E402
from families.jina_embeddings_v3 import quantization as Q  # noqa: E402

KEY = "jina_embeddings_v3-h1024-l24-i4096-v250002"
CONFIG = {
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "intermediate_size": 4096,
    "vocab_size": 250002,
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
    assert set(entries) == {Q.projection_name(i, p) for i in range(24) for p in Q.PROJECTIONS}
    assert all(isinstance(v, float) and 0 < v < 1 for v in entries.values())
    assert len(Q.gemm_input_scales(CONFIG, entries)) == 24 * len(Q.PROJECTIONS)
    # The attention output projection stays fp16 (TensorRT 11.4 limit).
    assert not any("out_proj" in name for name in entries)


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


def test_gemm_scales_by_projection():
    table = _table(2, 0.25, **{"layers.1.mixer.Wqkv": 0.5})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert set(scales) == set(table)
    assert scales["layers.1.mixer.Wqkv"] == 0.5 and scales["layers.1.mlp.fc2"] == 0.25


def test_null_scale_keeps_the_gemm_fp16():
    table = _table(2, **{"layers.1.mixer.Wqkv": None, "layers.0.mlp.fc2": None})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert "layers.1.mixer.Wqkv" not in scales and "layers.0.mlp.fc2" not in scales
    assert len(scales) == 2 * len(Q.PROJECTIONS) - 2


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layers.0.mlp.fc2": 0.0}),
        _table(2, **{"layers.0.mlp.fc2": float("nan")}),
        _table(2, **{"layers.0.mlp.fc2": "0.5"}),
        _table(2, **{"layers.0.mlp.fc2": True}),
        {k: v for k, v in _table(2).items() if k != "layers.1.mixer.Wqkv"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales({"num_hidden_layers": 2}, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales({"num_hidden_layers": 1}, _table(1, None))


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["roberta.encoder.layers.0.mlp.fc2.weight"]
    Q.reject_quantized_checkpoint({}, tmp_path, plain)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {}, tmp_path, plain + ["roberta.encoder.layers.0.input_scale"]
        )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {"quantization_config": {"quant_algo": "FP8"}}, tmp_path, plain
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain)


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"quantization": "int4"}, NotImplementedError),
        ({"quantization": "nvfp4"}, NotImplementedError),
        ({"precision": "fp32"}, ValueError),
    ],
)
def test_build_refuses_unsupported_quantization_requests(tmp_path, update, error):
    from tensorrt_model_connect import BuildRequest

    from families.jina_embeddings_v3.model import build

    values = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "jina.bundle",
        family="jina_embeddings_v3",
        precision="fp16",
        task="text_to_embedding",
        quantization="fp8",
    )
    values.update(update)
    with pytest.raises(error, match="quantization"):
        build(BuildRequest(**values), None)


def test_build_engine_refuses_fp8_in_fp32():
    pytest.importorskip("tensorrt")
    from families.jina_embeddings_v3.model import build_engine

    with pytest.raises(ValueError, match="requires precision fp16"):
        build_engine({}, [{}, {}], {}, 8, False, "fp32", {"layers.0.mlp.fc2": 1.0})


def test_calibration_names_and_outliers():
    assert calibration.module_projection("layers.7.self_attn.k_proj") == "layers.7.mixer.Wqkv"
    assert calibration.module_projection("model.layers.7.mlp.fc1") == "layers.7.mlp.fc1"
    assert calibration.module_projection("layers.7.self_attn.o_proj") is None
    assert calibration.module_projection("layers.7.self_attn.q_proj.base_layer") is None
    assert calibration.module_projection("pooler.dense") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"layers.{i}.mlp.fc2": 1.0 for i in range(9)}
        | {"layers.9.mlp.fc2": 30.0, "layers.0.mlp.fc1": 30.0}
    )
    assert excluded == ["layers.9.mlp.fc2"] and len(kept) == 10


TINY = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "layer_norm_eps": 1e-5,
    "rotary_emb_base": 10000.0,
}


def _tiny_weights():
    rng = np.random.default_rng(3)

    def w(*shape, scale=0.1):
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    h, i = 64, 128
    weights = {
        "roberta.embeddings.word_embeddings.weight": w(96, h, scale=1.0),
        "roberta.embeddings.token_type_embeddings.weight": w(1, h),
        "roberta.emb_ln.weight": 1 + w(h),
        "roberta.emb_ln.bias": w(h),
    }
    adapters = [{}, {}]
    for adapter in adapters:
        for name, rows in (("word_embeddings", 96), ("token_type_embeddings", 1)):
            key = f"roberta.embeddings.{name}"
            adapter[key + ".lora_embedding_A"] = w(4, rows)
            adapter[key + ".lora_embedding_B"] = w(h, 4)
    for layer in range(2):
        p = f"roberta.encoder.layers.{layer}"
        for name, (rows, cols) in {
            "mixer.Wqkv": (3 * h, h),
            "mixer.out_proj": (h, h),
            "mlp.fc1": (i, h),
            "mlp.fc2": (h, i),
        }.items():
            weights[f"{p}.{name}.weight"] = w(rows, cols)
            weights[f"{p}.{name}.bias"] = w(rows)
        for norm in ("norm1", "norm2"):
            weights[f"{p}.{norm}.weight"] = 1 + w(h)
            weights[f"{p}.{norm}.bias"] = w(h)
        lora = {f"{p}.self_attn.{q}_proj": (h, h) for q in "qkv"}
        lora |= {f"{p}.mixer.out_proj": (h, h), f"{p}.mlp.fc1": (i, h), f"{p}.mlp.fc2": (h, i)}
        for adapter in adapters:
            for key, (rows, cols) in lora.items():
                adapter[key + ".lora_A.weight"] = w(4, cols)
                adapter[key + ".lora_B.weight"] = w(rows, 4)
    return weights, adapters


def _tiny_run(fp8_scales):
    trt = pytest.importorskip("tensorrt")
    import torch

    from families.jina_embeddings_v3.model import build_engine

    length = 16
    weights, adapters = _tiny_weights()
    plan = build_engine(weights, adapters, TINY, length, False, "fp16", fp8_scales)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    feeds = {
        "input_ids": torch.arange(length, dtype=torch.int32, device="cuda") * 5 % 96,
        "attention_mask": torch.ones(length, dtype=torch.int32, device="cuda"),
        "adapter_id": torch.tensor([2], dtype=torch.int32, device="cuda"),
    }
    feeds["attention_mask"][12:] = 0
    for name, tensor in feeds.items():
        context.set_tensor_address(name, tensor.data_ptr())
    out = torch.zeros((1, 64), device="cuda")
    context.set_tensor_address("embedding", out.data_ptr())
    stream = torch.cuda.Stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return out[0].cpu().numpy(), layers.lower()


def test_tiny_fp8_engine_matches_fp16():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 engines need an Ada, Hopper or Blackwell GPU")
    scales = Q.gemm_input_scales(TINY, _table(2, 0.02))
    fp16, _ = _tiny_run(None)
    fp8, layers = _tiny_run(scales)
    assert np.isfinite(fp8).all() and abs(np.linalg.norm(fp8) - 1) < 1e-3
    assert float(np.dot(fp16, fp8)) > 0.99
    assert "fp8" in layers or "e4m3" in layers
