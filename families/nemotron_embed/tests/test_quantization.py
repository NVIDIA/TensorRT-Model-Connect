# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron embedding FP8 self-quantization: recipe, scale file, refusals, tiny engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorrt")
ml_dtypes = pytest.importorskip("ml_dtypes")

from families.nemotron_embed import calibrate_fp8_scales as calibration  # noqa: E402
from families.nemotron_embed import quantization as Q  # noqa: E402

KEY_1B = "nemotron_embed-h2048-l16-i6144-kv8-v131072"
CONFIG_1B = {
    "hidden_size": 2048,
    "num_hidden_layers": 16,
    "intermediate_size": 6144,
    "num_key_value_heads": 8,
    "vocab_size": 131072,
}


def _table(layers, value=0.5, **overrides):
    table = {Q.projection_name(i, p): value for i in range(layers) for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_scale_key_of_the_1b_checkpoint():
    assert Q.scale_key(CONFIG_1B) == KEY_1B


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
    bf16 = {
        "layers.2.mlp.down_proj",
        "layers.15.mlp.gate_proj",
        *(f"layers.{i}.self_attn.q_proj" for i in (1, 2, 3, 13, 15)),
    }
    assert (
        set(Q.gemm_input_scales(CONFIG_1B, entries))
        == {Q.projection_name(i, gemm[0]) for i in range(16) for gemm in Q.GEMMS} - bf16
    )


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(CONFIG_1B | {"num_hidden_layers": 2})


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
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert set(scales) == {Q.projection_name(i, gemm[0]) for i in range(2) for gemm in Q.GEMMS}
    assert scales["layers.1.self_attn.q_proj"] == 0.5
    assert scales["layers.0.mlp.down_proj"] == 0.25


def test_null_scale_keeps_the_gemm_bf16():
    table = _table(2, **{"layers.1.mlp.up_proj": None, "layers.0.mlp.down_proj": None})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert "layers.1.mlp.gate_proj" not in scales and "layers.0.mlp.down_proj" not in scales
    assert len(scales) == 4


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layers.0.mlp.down_proj": 0.0}),
        _table(2, **{"layers.0.mlp.down_proj": float("nan")}),
        _table(2, **{"layers.0.mlp.down_proj": "0.5"}),
        {k: v for k, v in _table(2).items() if k != "layers.1.self_attn.v_proj"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales({"num_hidden_layers": 2}, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales({"num_hidden_layers": 1}, _table(1, None))


def _request(**update):
    values = dict(
        task="text_to_embedding",
        backend="trt",
        dynamic_kv_cache=False,
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="fp8",
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
    )
    values.update(update)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"quantization": "int4"}, NotImplementedError),
        ({"quantization": "nvfp4"}, NotImplementedError),
        ({"precision": "fp32"}, ValueError),
        ({"precision": "fp16"}, ValueError),
    ],
)
def test_build_refuses_unsupported_quantization_requests(update, error):
    from families.nemotron_embed.model import build

    with pytest.raises(error, match="quantization"):
        build(_request(**update), None)


def test_build_engine_refuses_fp8_in_fp32():
    from families.nemotron_embed.model import build_engine

    with pytest.raises(ValueError, match="requires precision bf16"):
        build_engine({}, {}, 8, "fp32", fp8_scales={"layers.0.mlp.down_proj": 1.0})


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["language_model.layers.0.mlp.up_proj.weight"]
    Q.reject_quantized_checkpoint({}, tmp_path, plain)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {}, tmp_path, plain + ["language_model.layers.0.mlp.up_proj.weight_scale"]
        )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {"quantization_config": {"quant_algo": "NVFP4"}}, tmp_path, plain
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain)


def test_calibration_names_and_outliers():
    assert (
        calibration.module_projection("language_model.layers.7.self_attn.k_proj")
        == "layers.7.self_attn.k_proj"
    )
    assert calibration.module_projection("layers.7.mlp.gate_proj") == "layers.7.mlp.gate_proj"
    assert calibration.module_projection("language_model.layers.7.self_attn.o_proj") is None
    assert calibration.module_projection("language_model.layers.7.mlp.act_fn") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"layers.{i}.mlp.down_proj": 1.0 for i in range(9)}
        | {"layers.9.mlp.down_proj": 30.0, "layers.0.mlp.up_proj": 30.0}
    )
    assert excluded == ["layers.9.mlp.down_proj"] and len(kept) == 10


def test_calibration_keeps_the_most_sensitive_gemms_bf16(monkeypatch):
    assert calibration.gemm_projections("layers.3.mlp.gate_proj") == [
        "layers.3.mlp.gate_proj",
        "layers.3.mlp.up_proj",
    ]
    assert calibration.gemm_projections("layers.0.mlp.down_proj") == ["layers.0.mlp.down_proj"]
    monkeypatch.setattr(calibration, "KEEP_BF16_GEMMS", 2)
    table = _table(2)
    ranked = [
        ("layers.1.self_attn.q_proj", 3.0),
        ("layers.0.mlp.gate_proj", 2.0),
        ("layers.0.mlp.down_proj", 1.0),
    ]
    assert calibration.keep_bf16(table, ranked) == [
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


TINY = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_hidden_layers": 2,
    "vocab_size": 64,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 262144,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
    },
}


def _tiny_weights():
    rng = np.random.default_rng(3)

    def w(*shape, scale=0.1):
        return (scale * rng.standard_normal(shape)).astype(ml_dtypes.bfloat16).astype(np.float32)

    h, i, q, kv = 64, 128, 64, 32
    weights = {
        "language_model.embed_tokens.weight": w(64, h, scale=1.0),
        "language_model.norm.weight": w(h) + 1,
    }
    for layer in range(2):
        p = f"language_model.layers.{layer}"
        weights |= {
            f"{p}.input_layernorm.weight": w(h) + 1,
            f"{p}.post_attention_layernorm.weight": w(h) + 1,
            f"{p}.self_attn.q_proj.weight": w(q, h),
            f"{p}.self_attn.k_proj.weight": w(kv, h),
            f"{p}.self_attn.v_proj.weight": w(kv, h),
            f"{p}.self_attn.o_proj.weight": w(h, q),
            f"{p}.mlp.gate_proj.weight": w(i, h),
            f"{p}.mlp.up_proj.weight": w(i, h),
            f"{p}.mlp.down_proj.weight": w(h, i),
        }
    return weights


def _tiny_run(fp8_scales):
    import tensorrt as trt
    import torch

    from families.nemotron_embed.model import build_engine

    length = 16
    plan = build_engine(_tiny_weights(), TINY, length, "bf16", fp8_scales=fp8_scales)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    ids = torch.arange(length, dtype=torch.int32, device="cuda") % 64
    mask = torch.ones(length, dtype=torch.int32, device="cuda")
    mask[12:] = 0
    out = torch.zeros(1, 64, dtype=torch.float32, device="cuda")
    for name, tensor in (("input_ids", ids), ("attention_mask", mask), ("embedding", out)):
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return out[0].cpu().numpy(), layers.lower()


def test_tiny_fp8_engine_matches_bf16():
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 engines need an Ada, Hopper or Blackwell GPU")
    scales = Q.gemm_input_scales(TINY, _table(2, 0.02))
    bf16, _ = _tiny_run(None)
    fp8, layers = _tiny_run(scales)
    assert np.isfinite(fp8).all() and abs(np.linalg.norm(fp8) - 1) < 1e-4
    assert float(np.dot(bf16, fp8)) > 0.99
    assert "fp8" in layers or "e4m3" in layers


def _tiny_pytorch_fp32_reference(weights, ids_np, mask_np):
    import torch
    from transformers.models.ministral3.configuration_ministral3 import Ministral3Config
    from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding

    cfg = TINY
    length = len(ids_np)
    width = cfg["hidden_size"]
    heads, kv_heads, dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    rotary = Ministral3RotaryEmbedding(Ministral3Config(**cfg))
    with torch.no_grad():
        cos, sin = rotary(torch.empty(1, length, width), torch.arange(length).reshape(1, -1))
    cos = cos.view(1, 1, length, dim).float()
    sin = sin.view(1, 1, length, dim).float()

    def rms(x, w):
        return (
            x / torch.sqrt((x * x).mean(-1, keepdim=True) + cfg["rms_norm_eps"])
        ) * torch.tensor(w).float()

    def rope(x):
        return x * cos + torch.cat((-x[..., dim // 2 :], x[..., : dim // 2]), dim=-1) * sin

    hidden = torch.tensor(weights["language_model.embed_tokens.weight"]).float()[ids_np]
    mask_bool = torch.tensor(mask_np, dtype=torch.bool).view(1, 1, 1, length)
    for layer in range(cfg["num_hidden_layers"]):
        p = f"language_model.layers.{layer}"
        n1 = rms(hidden, weights[p + ".input_layernorm.weight"])
        q = rope(
            (n1 @ torch.tensor(weights[p + ".self_attn.q_proj.weight"]).float().T)
            .view(1, length, heads, dim)
            .transpose(1, 2)
        )
        k = rope(
            (n1 @ torch.tensor(weights[p + ".self_attn.k_proj.weight"]).float().T)
            .view(1, length, kv_heads, dim)
            .transpose(1, 2)
        )
        v = (
            (n1 @ torch.tensor(weights[p + ".self_attn.v_proj.weight"]).float().T)
            .view(1, length, kv_heads, dim)
            .transpose(1, 2)
        )
        k_exp = k.repeat_interleave(heads // kv_heads, dim=1)
        v_exp = v.repeat_interleave(heads // kv_heads, dim=1)
        scores = (q @ k_exp.transpose(-1, -2)) / (dim**0.5)
        scores = scores.masked_fill(~mask_bool, float("-inf"))
        ctx = (torch.softmax(scores, dim=-1) @ v_exp).transpose(1, 2).reshape(length, heads * dim)
        hidden = hidden + ctx @ torch.tensor(weights[p + ".self_attn.o_proj.weight"]).float().T
        n2 = rms(hidden, weights[p + ".post_attention_layernorm.weight"])
        gate = torch.nn.functional.silu(
            n2 @ torch.tensor(weights[p + ".mlp.gate_proj.weight"]).float().T
        )
        up = n2 @ torch.tensor(weights[p + ".mlp.up_proj.weight"]).float().T
        hidden = hidden + (gate * up) @ torch.tensor(weights[p + ".mlp.down_proj.weight"]).float().T
    hidden = rms(hidden, weights["language_model.norm.weight"])
    valid_f = torch.tensor(mask_np, dtype=torch.float32).view(length, 1)
    mean = (hidden * valid_f).sum(0, keepdim=True) / valid_f.sum()
    return (mean / torch.linalg.norm(mean)).numpy()[0]


def test_tiny_bf16_and_fp8_match_pytorch_across_padding_lengths():
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    from families.nemotron_embed.model import build_engine

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 engines need an Ada, Hopper or Blackwell GPU")

    length = 16
    weights = _tiny_weights()
    scales = Q.gemm_input_scales(TINY, _table(2, 0.02))
    bf16_engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
        build_engine(weights, TINY, length, "bf16", fp8_scales=None)
    )
    fp8_engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
        build_engine(weights, TINY, length, "bf16", fp8_scales=scales)
    )
    bf16_ctx = bf16_engine.create_execution_context()
    fp8_ctx = fp8_engine.create_execution_context()

    def run(ctx, ids_np, mask_np):
        ids_t = torch.tensor(ids_np, dtype=torch.int32, device="cuda")
        msk_t = torch.tensor(mask_np, dtype=torch.int32, device="cuda")
        out_t = torch.zeros((1, 64), dtype=torch.float32, device="cuda")
        for name, tensor in (("input_ids", ids_t), ("attention_mask", msk_t), ("embedding", out_t)):
            ctx.set_tensor_address(name, tensor.data_ptr())
        stream = torch.cuda.Stream()
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return out_t[0].cpu().numpy()

    base_ids = np.arange(length, dtype=np.int32) % 64
    alt_pad_ids = np.array(list(range(12)) + [63, 62, 61, 60], dtype=np.int32)
    outputs_by_case = {}
    for label, ids_np, mask_np in (
        ("valid_1", base_ids, np.array([1] + [0] * 15, dtype=np.int32)),
        ("valid_12", base_ids, np.array([1] * 12 + [0] * 4, dtype=np.int32)),
        ("valid_12_altpad", alt_pad_ids, np.array([1] * 12 + [0] * 4, dtype=np.int32)),
        ("valid_16", base_ids, np.ones(length, dtype=np.int32)),
    ):
        ref = _tiny_pytorch_fp32_reference(weights, ids_np, mask_np)
        bf16_out = run(bf16_ctx, ids_np, mask_np)
        fp8_out = run(fp8_ctx, ids_np, mask_np)
        assert float(np.dot(ref, bf16_out)) > 0.999, label
        assert float(np.dot(ref, fp8_out)) > 0.99, label
        outputs_by_case[label] = (bf16_out, fp8_out)
    # Changing padded token IDs must not affect the embedding.
    np.testing.assert_array_equal(
        outputs_by_case["valid_12"][0], outputs_by_case["valid_12_altpad"][0]
    )
    np.testing.assert_array_equal(
        outputs_by_case["valid_12"][1], outputs_by_case["valid_12_altpad"][1]
    )
