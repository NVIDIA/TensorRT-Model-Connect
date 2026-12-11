# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builder, checkpoint validation, and precision regression tests for I-BERT."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.ibert.checkpoint import expected_weight_shapes, validate_state_dict
from families.ibert.config import IBertConfig, gpt2_byte_symbols
from families.ibert.graph import build_engine
from families.ibert.model import build


def _tiny_config(**overrides) -> IBertConfig:
    base = dict(
        vocab_size=264,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return IBertConfig(**base)


def _random_state_dict(config: IBertConfig, seed: int = 0) -> dict:
    import torch

    rng = np.random.default_rng(seed)
    state = {}
    for name, shape in expected_weight_shapes(config).items():
        if name.endswith("LayerNorm.weight") or name.endswith("layer_norm.weight"):
            arr = np.ones(shape, dtype=np.float32) + rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        elif name.endswith(".bias"):
            arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        state[name] = torch.from_numpy(arr)
    state["lm_head.decoder.weight"] = state["ibert.embeddings.word_embeddings.weight"].clone()
    return state


def _run_trt_engine(plan: bytes, input_ids: np.ndarray, position_ids: np.ndarray, attention_mask: np.ndarray, vocab_size: int) -> np.ndarray:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()

    seq_len = int(input_ids.shape[0])
    d_ids = torch.from_numpy(input_ids.astype(np.int32)).cuda()
    d_pos = torch.from_numpy(position_ids.astype(np.int32)).cuda()
    d_mask = torch.from_numpy(attention_mask.astype(np.int32)).cuda()
    d_out = torch.empty((seq_len, vocab_size), dtype=torch.float32, device="cuda")

    context.set_tensor_address("input_ids", int(d_ids.data_ptr()))
    context.set_tensor_address("position_ids", int(d_pos.data_ptr()))
    context.set_tensor_address("attention_mask", int(d_mask.data_ptr()))
    context.set_tensor_address("logits", int(d_out.data_ptr()))
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return d_out.cpu().numpy()


def _pytorch_reference_logits(config: IBertConfig, state: dict, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    import torch
    from transformers import IBertConfig as HfIBertConfig, IBertForMaskedLM

    hf_cfg = HfIBertConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        hidden_act="gelu",
        max_position_embeddings=config.max_position_embeddings,
        type_vocab_size=config.type_vocab_size,
        layer_norm_eps=config.layer_norm_eps,
        pad_token_id=config.pad_token_id,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        quant_mode=False,
        tie_word_embeddings=config.tie_word_embeddings,
    )
    model = IBertForMaskedLM(hf_cfg).eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected
    # Explicitly bind decoder bias to lm_head.bias matching _tied_weights_keys.
    model.lm_head.decoder.bias = model.lm_head.bias
    assert "lm_head.bias" not in missing

    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([input_ids.tolist()], dtype=torch.long),
            attention_mask=torch.tensor([attention_mask.tolist()], dtype=torch.long),
        ).logits[0]
    return out.numpy()


def _make_position_ids(input_ids: np.ndarray, pad_token_id: int) -> np.ndarray:
    pos = np.full_like(input_ids, pad_token_id)
    count = 0
    for i, tid in enumerate(input_ids):
        if int(tid) != pad_token_id:
            count += 1
            pos[i] = count + pad_token_id
    return pos


def test_validate_state_dict_enforces_shapes_finiteness_and_ties() -> None:
    torch = pytest.importorskip("torch")
    cfg = _tiny_config()
    state = _random_state_dict(cfg, seed=1)
    weights = validate_state_dict(state, cfg)
    assert "lm_head.decoder.weight" in weights

    # Untied conflicting decoder weight rejected when tie_word_embeddings=True.
    bad_tie = dict(state)
    bad_tie["lm_head.decoder.weight"] = state["lm_head.decoder.weight"] + 1.0
    with pytest.raises(ValueError, match="differs from word_embeddings"):
        validate_state_dict(bad_tie, cfg)

    # Conflicting decoder bias rejected.
    bad_bias = dict(state)
    bad_bias["lm_head.decoder.bias"] = state["lm_head.bias"] + 0.5
    with pytest.raises(ValueError, match="decoder.bias"):
        validate_state_dict(bad_bias, cfg)

    # Non-finite weight rejected.
    bad_nan = dict(state)
    t = state["lm_head.bias"].clone()
    t[0] = float("nan")
    bad_nan["lm_head.bias"] = t
    with pytest.raises(ValueError, match="non-finite"):
        validate_state_dict(bad_nan, cfg)

    # Wrong shape rejected.
    bad_shape = dict(state)
    bad_shape["lm_head.dense.bias"] = torch.zeros(cfg.hidden_size + 1)
    with pytest.raises(ValueError, match="expected"):
        validate_state_dict(bad_shape, cfg)


@pytest.mark.parametrize(
    "overrides,exc",
    [
        ({"task": "encoding"}, ValueError),
        ({"backend": "onnx"}, ValueError),
        ({"precision": "bf16"}, ValueError),
        ({"quantization": "fp8"}, ValueError),
        ({"fp32_layers": ["layer0"]}, ValueError),
        ({"max_batch_size": 2}, ValueError),
        ({"tensor_parallel_size": 2}, ValueError),
        ({"context_parallel_size": 2}, ValueError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"mtp_seq_len": 4}, NotImplementedError),
        ({"image_height": 224}, ValueError),
    ],
)
def test_build_rejects_unsupported_request_options(tmp_path: Path, overrides: dict, exc: type[Exception]) -> None:
    defaults = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="ibert",
        task="masked_text_to_token_scores",
        backend="trt",
        precision="fp32",
        quantization=None,
        fp32_layers=(),
        max_batch_size=1,
        max_sequence_length=16,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        verbose=False,
    )
    defaults.update(overrides)
    with pytest.raises(exc):
        build(SimpleNamespace(**defaults), writer=None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision,atol", [("fp32", 1e-4), ("fp16", 5e-2)])
def test_tiny_ibert_graph_matches_pytorch_reference(precision: str, atol: float) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    cfg = _tiny_config()
    state = _random_state_dict(cfg, seed=7)
    weights = validate_state_dict(state, cfg)
    seq_len = 8
    plan = build_engine(cfg, weights, seq_len, precision)

    input_ids = np.array([0, 10, 20, 260, 30, 2, 1, 1], dtype=np.int32)
    attention_mask = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)
    position_ids = _make_position_ids(input_ids, cfg.pad_token_id)

    native = _run_trt_engine(plan, input_ids, position_ids, attention_mask, cfg.vocab_size)
    reference = _pytorch_reference_logits(cfg, state, input_ids, attention_mask)

    assert np.isfinite(native).all()
    max_diff = float(np.max(np.abs(native[:6] - reference[:6])))
    assert max_diff <= atol, f"precision={precision} max_diff={max_diff} > {atol}"


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_precision_boundaries_prevent_overflow() -> None:
    """Verify FP16 graph keeps LayerNorm, projections, attention, exact GELU, and LM logits in FP32.

    Case A stresses LayerNorm variance (x^2 > 65504), large Q/K projections, and large FFN
    projections with normal LM bias under a tight absolute error bound.
    Case B independently stresses LM-head logits exceeding FP16 max (> 65504) under a tight
    absolute error bound.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    cfg = _tiny_config(num_hidden_layers=1, hidden_size=16, num_attention_heads=1, intermediate_size=16)
    input_ids = np.array([0, 12, 260, 2, 1, 1], dtype=np.int32)
    attention_mask = np.array([1, 1, 1, 1, 0, 0], dtype=np.int32)
    position_ids = _make_position_ids(input_ids, cfg.pad_token_id)

    # Case A: encoder LayerNorm (x^2 > 65504) + large Q/K + large FFN projections with normal LM head.
    cfg_a = _tiny_config(
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=1,
        intermediate_size=16,
        tie_word_embeddings=False,
    )
    state_a = _random_state_dict(cfg_a, seed=11)
    state_a["ibert.embeddings.word_embeddings.weight"] = (
        state_a["ibert.embeddings.word_embeddings.weight"] * 8000.0
    )
    state_a["ibert.encoder.layer.0.attention.self.query.weight"] = torch.full(
        (cfg_a.hidden_size, cfg_a.hidden_size), 5000.0, dtype=torch.float32
    )
    state_a["ibert.encoder.layer.0.attention.self.key.weight"] = torch.full(
        (cfg_a.hidden_size, cfg_a.hidden_size), 5000.0, dtype=torch.float32
    )
    state_a["ibert.encoder.layer.0.intermediate.dense.weight"] = torch.full(
        (cfg_a.intermediate_size, cfg_a.hidden_size), 6000.0, dtype=torch.float32
    )
    weights_a = validate_state_dict(state_a, cfg_a)
    plan_a = build_engine(cfg_a, weights_a, 6, "fp16")
    native_a = _run_trt_engine(plan_a, input_ids, position_ids, attention_mask, cfg_a.vocab_size)
    ref_a = _pytorch_reference_logits(cfg_a, state_a, input_ids, attention_mask)
    assert np.isfinite(native_a[:4]).all(), "FP16 encoder overflowed on FP32 boundary stress test"
    abs_err_a = float(np.max(np.abs(native_a[:4] - ref_a[:4])))
    assert abs_err_a < 5e-2, f"FP16 encoder stress absolute error too large: {abs_err_a}"

    # Case B: LM-head logits exceeding FP16 max (> 65504) with tight absolute error bound.
    state_b = _random_state_dict(cfg, seed=13)
    state_b["lm_head.bias"] = torch.full((cfg.vocab_size,), 75000.0, dtype=torch.float32)
    weights_b = validate_state_dict(state_b, cfg)
    plan_b = build_engine(cfg, weights_b, 6, "fp16")
    native_b = _run_trt_engine(plan_b, input_ids, position_ids, attention_mask, cfg.vocab_size)
    ref_b = _pytorch_reference_logits(cfg, state_b, input_ids, attention_mask)
    assert np.isfinite(native_b[:4]).all(), "FP16 LM head overflowed above 65504"
    assert float(np.max(native_b[:4])) > 65504.0, "LM stress test must exceed FP16 max"
    abs_err_b = float(np.max(np.abs(native_b[:4] - ref_b[:4])))
    assert abs_err_b < 5e-2, f"FP16 LM head stress absolute error too large: {abs_err_b}"

    # Case C: subnormal-underflow encoder weights (1e-8..2.5e-8, strictly below FP16 min subnormal
    # 5.96e-8 so unscaled float16 casts every entry to 0.0) preserved by per-row FP32 scaling.
    cfg_c = _tiny_config(
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=1,
        intermediate_size=16,
        layer_norm_eps=1e-16,
    )
    state_c = _random_state_dict(cfg_c, seed=19)
    state_c["ibert.encoder.layer.0.attention.output.LayerNorm.weight"] = torch.zeros(
        cfg_c.hidden_size, dtype=torch.float32
    )
    state_c["ibert.encoder.layer.0.attention.output.LayerNorm.bias"] = torch.zeros(
        cfg_c.hidden_size, dtype=torch.float32
    )
    state_c["ibert.encoder.layer.0.intermediate.dense.bias"] = torch.full(
        (cfg_c.intermediate_size,), 10.0, dtype=torch.float32
    )
    subnormal_w = torch.linspace(
        1e-8, 2.5e-8, cfg_c.hidden_size * cfg_c.intermediate_size, dtype=torch.float32
    ).reshape(cfg_c.hidden_size, cfg_c.intermediate_size)
    assert np.all(subnormal_w.numpy().astype(np.float16) == 0.0)
    state_c["ibert.encoder.layer.0.output.dense.weight"] = subnormal_w
    state_c["ibert.encoder.layer.0.output.dense.bias"] = torch.zeros(
        cfg_c.hidden_size, dtype=torch.float32
    )
    weights_c = validate_state_dict(state_c, cfg_c)
    plan_c = build_engine(cfg_c, weights_c, 6, "fp16")
    native_c = _run_trt_engine(plan_c, input_ids, position_ids, attention_mask, cfg_c.vocab_size)
    ref_c = _pytorch_reference_logits(cfg_c, state_c, input_ids, attention_mask)
    assert np.isfinite(native_c[:4]).all()
    abs_err_c = float(np.max(np.abs(native_c[:4] - ref_c[:4])))
    assert abs_err_c < 5e-2, f"FP16 subnormal-weight scaling absolute error too large: {abs_err_c}"
    # Confirm unscaled FP16 cast (which zeroes all entries below 5.96e-8) fails the bound.
    state_c_unscaled = dict(state_c)
    state_c_unscaled["ibert.encoder.layer.0.output.dense.weight"] = torch.from_numpy(
        subnormal_w.numpy().astype(np.float16).astype(np.float32)
    )
    ref_c_unscaled = _pytorch_reference_logits(cfg_c, state_c_unscaled, input_ids, attention_mask)
    assert float(np.max(np.abs(ref_c[:4] - ref_c_unscaled[:4]))) > 0.2


@pytest.mark.gpu
@pytest.mark.trt
def test_exact_gelu_matches_erf_not_tanh() -> None:
    """Confirm the graph implements exact erf GELU rather than the tanh approximation."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    cfg = _tiny_config(num_hidden_layers=1, hidden_size=8, num_attention_heads=1, intermediate_size=8)
    state = _random_state_dict(cfg, seed=23)
    # Amplify intermediate pre-activations where exact erf GELU vs tanh GELU differs most (~x in [0.5, 2.5]).
    state["ibert.encoder.layer.0.intermediate.dense.weight"] = (
        state["ibert.encoder.layer.0.intermediate.dense.weight"] * 20.0
    )
    state["ibert.encoder.layer.0.output.dense.weight"] = (
        state["ibert.encoder.layer.0.output.dense.weight"] * 20.0
    )
    weights = validate_state_dict(state, cfg)
    seq_len = 4
    plan = build_engine(cfg, weights, seq_len, "fp32")

    input_ids = np.array([0, 5, 260, 2], dtype=np.int32)
    attention_mask = np.array([1, 1, 1, 1], dtype=np.int32)
    position_ids = _make_position_ids(input_ids, cfg.pad_token_id)

    native = _run_trt_engine(plan, input_ids, position_ids, attention_mask, cfg.vocab_size)
    reference = _pytorch_reference_logits(cfg, state, input_ids, attention_mask)
    assert float(np.max(np.abs(native - reference))) <= 1e-4
    # Sanity check that erf and tanh approximations measurably differ at x=1.5.
    x = 1.5
    exact = 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    approx = 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    assert abs(exact - approx) > 1e-4


@pytest.mark.gpu
@pytest.mark.trt
def test_wrong_position_offset_fails_logit_gate() -> None:
    """Negative control: 0-based position IDs instead of RoBERTa pad_id+1 offset fail the gate."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    cfg = _tiny_config(num_hidden_layers=2)
    state = _random_state_dict(cfg, seed=31)
    weights = validate_state_dict(state, cfg)
    seq_len = 8
    plan = build_engine(cfg, weights, seq_len, "fp32")

    input_ids = np.array([0, 10, 20, 260, 30, 2, 1, 1], dtype=np.int32)
    attention_mask = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)
    wrong_position_ids = np.arange(seq_len, dtype=np.int32)

    broken = _run_trt_engine(plan, input_ids, wrong_position_ids, attention_mask, cfg.vocab_size)
    reference = _pytorch_reference_logits(cfg, state, input_ids, attention_mask)
    broken_err = float(np.max(np.abs(broken[:6] - reference[:6])))
    assert broken_err > 5e-2, f"Expected wrong position IDs to diverge clearly, got {broken_err}"


def test_fp16_rejects_overflowing_encoder_weight(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    cfg = _tiny_config(num_hidden_layers=1)
    state = _random_state_dict(cfg, seed=3)
    state["ibert.encoder.layer.0.attention.self.query.weight"] = torch.full(
        (cfg.hidden_size, cfg.hidden_size), 1e5, dtype=torch.float32
    )
    weights = validate_state_dict(state, cfg)
    with pytest.raises(ValueError, match="overflows target dtype"):
        build_engine(cfg, weights, 4, "fp16")


def test_safetensors_header_validated_before_loading_data(tmp_path: Path, monkeypatch) -> None:
    """Header check rejects wrong shapes/dtypes before safe_open allocates tensor buffers."""
    import json
    import struct

    from families.ibert import checkpoint

    cfg = _tiny_config(num_hidden_layers=1)
    header = {
        "ibert.embeddings.word_embeddings.weight": {
            "dtype": "F32",
            "shape": [cfg.vocab_size + 1, cfg.hidden_size],
            "data_offsets": [0, 4],
        }
    }
    raw_header = json.dumps(header).encode("utf-8")
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"\x00" * 4)

    def _forbid_open(*_args, **_kwargs):
        raise AssertionError("safe_open must not be called when header validation fails")

    import safetensors

    monkeypatch.setattr(safetensors, "safe_open", _forbid_open)
    with pytest.raises(ValueError, match="expected"):
        checkpoint.load_weights(tmp_path, cfg)


def test_e2e_selector_handles_other_family_params_and_deselection() -> None:
    """Validate --e2e-testcase accepts sibling E2E params and -k deselected cases, ignoring non-E2E."""
    from families.ibert.tests import conftest as ibert_conftest, test_e2e

    other_item = SimpleNamespace(
        originalname="test_e2e",
        callspec=SimpleNamespace(id="clef-invoice", params={"case": "clef-invoice"}),
    )
    deselected_item = SimpleNamespace(
        originalname="test_e2e",
        callspec=SimpleNamespace(id="ibert-roberta-base-two-masks", params={"case_name": "ibert-roberta-base-two-masks"}),
    )
    active_item = SimpleNamespace(
        originalname="test_e2e",
        callspec=SimpleNamespace(id="ibert-roberta-base-single-mask", params={"case_name": "ibert-roberta-base-single-mask"}),
    )
    non_e2e_item = SimpleNamespace(
        originalname="test_unit",
        callspec=SimpleNamespace(id="not-an-e2e-case", params={"case_name": "not-an-e2e-case"}),
    )

    def _make_request(tc_arg: str, remaining_items: list):
        session = SimpleNamespace(items=remaining_items)
        ibert_conftest.pytest_collection_modifyitems(
            session, [other_item, deselected_item, active_item, non_e2e_item]
        )
        opts = {"--e2e-testcase": [tc_arg], "--e2e-model": [], "--e2e-models-file": None}
        cfg = SimpleNamespace(getoption=lambda key: opts[key])
        return SimpleNamespace(config=cfg, session=session)

    # Other family's `case` parameter + `-k` deselected I-BERT case must both pass.
    req_ok = _make_request("ibert-roberta-base-single-mask,ibert-roberta-base-two-masks,clef-invoice", [active_item])
    test_e2e._validate_selection("ibert-roberta-base-single-mask", req_ok)

    # Unknown typo or non-E2E test parameter must fail even when one valid I-BERT case matched.
    req_bad = _make_request("ibert-roberta-base-single-mask,not-an-e2e-case", [active_item, non_e2e_item])
    with pytest.raises(pytest.fail.Exception, match="not-an-e2e-case"):
        test_e2e._validate_selection("ibert-roberta-base-single-mask", req_bad)

    # Placeholder item with case_name=None (ID "None") must not satisfy `--e2e-testcase None`.
    placeholder = SimpleNamespace(
        originalname="test_e2e",
        callspec=SimpleNamespace(id="None", params={"case_name": None}),
    )
    session_none = SimpleNamespace(items=[placeholder])
    ibert_conftest.pytest_collection_modifyitems(session_none, [placeholder])
    opts_none = {"--e2e-testcase": ["None"], "--e2e-model": [], "--e2e-models-file": None}
    req_none = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda key: opts_none[key]),
        session=session_none,
    )
    with pytest.raises(pytest.fail.Exception, match="None"):
        test_e2e._validate_selection(None, req_none)


def test_gpt2_byte_symbols_complete() -> None:
    symbols = gpt2_byte_symbols()
    assert len(symbols) == 256
    assert len(set(symbols)) == 256
