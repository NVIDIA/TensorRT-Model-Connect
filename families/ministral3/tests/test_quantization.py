# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ministral3 FP8 self-quantization: recipe, scale file, refusals, tiny engine."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.ministral3 import calibrate_fp8_scales as calibration  # noqa: E402
from families.ministral3 import quantization as Q  # noqa: E402
from families.ministral3.config import ModelConfig  # noqa: E402
from families.ministral3.tests.test_config import (  # noqa: E402
    CONFIG,
    MODULES,
    POOLING,
    SENTENCE,
    SENTENCE_BERT,
)
from tools.variant_coverage import covers_variant  # noqa: E402

KEY_1B = "ministral3-h2048-l16-i6144-kv8-v131072"


def _config(**update) -> ModelConfig:
    raw = copy.deepcopy(CONFIG)
    raw.update(update)
    pooling = dict(POOLING, word_embedding_dimension=raw["hidden_size"])
    return ModelConfig.from_dicts(
        raw, modules=MODULES, pooling=pooling, sentence=SENTENCE, sentence_bert=SENTENCE_BERT
    )


def _table(layers, value=0.5, **overrides):
    table = {Q.projection_name(i, p): value for i in range(layers) for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_scale_key_of_the_1b_checkpoint():
    assert Q.scale_key(_config()) == KEY_1B


def test_committed_scale_file_covers_every_projection_of_the_1b_model():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY_1B}
    entries = table[KEY_1B]
    assert set(entries) == {Q.projection_name(i, p) for i in range(16) for p in Q.PROJECTIONS}
    assert all(value > 0 and np.isfinite(value) for value in entries.values() if value is not None)
    # The projections of one GEMM read the same input, so the calibration gives them one scale.
    for i in range(16):
        for gemm in Q.GEMMS:
            values = {entries[Q.projection_name(i, p)] for p in gemm}
            assert len(values) == 1, (i, gemm)
    # BF16: the down projection of layer 2 (massive activation) and the 6 GEMMs whose FP8
    # error moved the embeddings most.
    bf16 = {name for name, value in entries.items() if value is None}
    assert "layers.2.mlp.down_proj" in bf16
    gemms = set(Q.gemm_input_scales(16, entries))
    assert len(gemms) == 16 * len(Q.GEMMS) - 7
    assert not any(name in bf16 for name in gemms)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(_config(num_hidden_layers=2))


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


def test_gemm_scales_use_the_first_projection_name_and_the_largest_value():
    table = _table(2, 0.25, **{"layers.1.self_attn.k_proj": 0.5})
    scales = Q.gemm_input_scales(2, table)
    assert set(scales) == {Q.projection_name(i, gemm[0]) for i in range(2) for gemm in Q.GEMMS}
    assert scales["layers.1.self_attn.q_proj"] == 0.5
    assert scales["layers.0.mlp.down_proj"] == 0.25


def test_null_scale_keeps_the_gemm_bf16():
    table = _table(2, **{"layers.1.mlp.up_proj": None, "layers.0.mlp.down_proj": None})
    scales = Q.gemm_input_scales(2, table)
    assert "layers.1.mlp.gate_proj" not in scales and "layers.0.mlp.down_proj" not in scales
    assert len(scales) == 4


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layers.0.mlp.down_proj": 0.0}),
        _table(2, **{"layers.0.mlp.down_proj": float("nan")}),
        _table(2, **{"layers.0.mlp.down_proj": "0.5"}),
        _table(2, **{"layers.0.mlp.down_proj": True}),
        {k: v for k, v in _table(2).items() if k != "layers.1.self_attn.v_proj"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales(2, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales(1, _table(1, None))


def test_quantized_checkpoint_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    Q.reject_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(CONFIG | {"quantization_config": {"quant_algo": "FP8"}})
    )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(tmp_path)


def test_calibration_names_and_outliers():
    assert calibration.module_projection("layers.7.self_attn.k_proj") == "layers.7.self_attn.k_proj"
    assert calibration.module_projection("model.layers.7.mlp.gate_proj") == "layers.7.mlp.gate_proj"
    assert calibration.module_projection("layers.7.self_attn.o_proj") is None
    assert calibration.module_projection("layers.7.mlp.act_fn") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"layers.{i}.mlp.down_proj": 1.0 for i in range(9)}
        | {"layers.9.mlp.down_proj": 30.0, "layers.0.mlp.up_proj": 30.0}
    )
    assert excluded == ["layers.9.mlp.down_proj"] and len(kept) == 10


def test_calibration_keeps_the_most_sensitive_gemms_bf16():
    assert calibration.gemm_projections("layers.3.mlp.gate_proj") == [
        "layers.3.mlp.gate_proj",
        "layers.3.mlp.up_proj",
    ]
    assert calibration.gemm_projections("layers.0.mlp.down_proj") == ["layers.0.mlp.down_proj"]
    table = _table(2)
    ranked = [
        ("layers.1.self_attn.q_proj", 3.0),
        ("layers.0.mlp.gate_proj", 2.0),
        ("layers.0.mlp.down_proj", 1.0),
    ]
    assert calibration.keep_bf16(table, ranked, 2) == [
        "layers.1.self_attn.q_proj",
        "layers.0.mlp.gate_proj",
    ]
    nulls = sorted(name for name, value in table.items() if value is None)
    assert nulls == [
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.up_proj",
        "layers.1.self_attn.k_proj",
        "layers.1.self_attn.q_proj",
        "layers.1.self_attn.v_proj",
    ]


def _request(model_dir, **update):
    values = dict(
        model_dir=model_dir,
        task="text_to_embedding",
        backend="trt",
        precision="bf16",
        quantization="fp8",
        fp32_layers=(),
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_sequence_length=None,
        verbose=False,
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
def test_build_refuses_unsupported_quantization_requests(tmp_path, update, error):
    from families.ministral3.model import build

    with pytest.raises(error, match="quantization"):
        build(_request(tmp_path, **update), None)


def test_build_engine_refuses_fp8_in_fp32():
    from families.ministral3.graph import build_engine

    with pytest.raises(ValueError, match="requires precision bf16"):
        build_engine(
            _config(),
            {},
            precision="fp32",
            max_sequence_length=8,
            opt_sequence_length=8,
            fp8_scales={"layers.0.mlp.down_proj": 1.0},
        )


TINY = dict(
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    num_hidden_layers=2,
    vocab_size=64,
)


def _tiny_weights(config):
    from families.ministral3.weights import expected_shapes

    rng = np.random.default_rng(3)
    weights = {}
    for name, shape in expected_shapes(config).items():
        value = 0.1 * rng.standard_normal(shape)
        if name.endswith("norm.weight"):
            value += 1
        elif name == "embed_tokens.weight":
            value *= 10
        weights[name] = value.astype(ml_dtypes.bfloat16)
    return weights


def _tiny_hidden(config, weights, fp8_scales):
    import tensorrt as trt
    import torch

    from families.ministral3.graph import build_engine

    plan = build_engine(
        config,
        weights,
        precision="bf16",
        max_sequence_length=32,
        opt_sequence_length=16,
        fp8_scales=fp8_scales,
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    ids = torch.arange(20, dtype=torch.int32, device="cuda") % config.vocab_size
    out = torch.empty((20, config.hidden_size), dtype=torch.float32, device="cuda")
    context.set_input_shape("input_ids", (20,))
    context.set_tensor_address("input_ids", ids.data_ptr())
    context.set_tensor_address("hidden_states", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return out.cpu().numpy(), layers.lower()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="bf16", quantization="fp8")
def test_tiny_fp8_engine_matches_bf16():
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
    config = _config(**TINY)
    weights = _tiny_weights(config)
    scales = Q.gemm_input_scales(2, _table(2, 4.0 / 448))
    bf16, _ = _tiny_hidden(config, weights, None)
    fp8, layers = _tiny_hidden(config, weights, scales)
    assert np.isfinite(fp8).all()
    cosine = (bf16 * fp8).sum(-1) / (np.linalg.norm(bf16, axis=-1) * np.linalg.norm(fp8, axis=-1))
    assert cosine.min() > 0.99, cosine.min()
    assert "fp8" in layers
