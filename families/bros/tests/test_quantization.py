# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization tests for BROS (build-time calibration, Q/DQ graph, request checks)."""

import re

import ml_dtypes
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

from families.bros.calibration_pages import PAGES
from families.bros.model import build
from families.bros.quantization import (
    FP8_E4M3_MAX,
    FP16_MIN_NORMAL,
    GEMMS,
    OUTLIER_RATIO,
    activation_amax,
    build_quant_context,
    calibration_inputs,
    input_scales_from_amax,
    page_words,
    quantize_fp8_weight,
    refuse_quantized_checkpoint,
)

TASK = "document_tokens_to_token_and_pooled_features"
# Vocabulary size of the tiny model; it holds every calibration word.
VOCAB = 1024


def _tiny_model(seed=5):
    import torch
    from transformers import BrosConfig, BrosModel

    torch.manual_seed(seed)
    config = BrosConfig(
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=96,
        num_hidden_layers=2,
        vocab_size=VOCAB,
        max_position_embeddings=128,
    )
    model = BrosModel(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    return config.to_dict(), weights, model


def _vocab_dir(tmp_path):
    """A WordPiece vocabulary of the calibration words (lower-cased, punctuation split off)."""
    words = sorted(
        {t for lines in PAGES for line in lines for t in re.findall(r"\w+|[^\w\s]", line.lower())}
    )
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    assert len(tokens) <= VOCAB
    (tmp_path / "vocab.txt").write_text("\n".join(tokens) + "\n")
    return tmp_path, len(tokens)


def test_quantize_fp8_weight_layout_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.normal(0.0, 0.05, size=(24, 16)).astype(np.float32)  # [out, in]
    weight[3] *= 40.0
    fp8 = quantize_fp8_weight(weight)
    assert fp8.packed.dtype == np.uint8 and fp8.packed.shape == (16, 24)  # [in, out]
    assert fp8.scales.dtype == np.float16 and fp8.scales.shape == (24,)
    np.testing.assert_allclose(fp8.scales, np.abs(weight).max(axis=1) / FP8_E4M3_MAX, rtol=1e-3)
    restored = fp8.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * fp8.scales.astype(
        np.float32
    )
    # e4m3 has 3 mantissa bits: the rounding error is at most 1/16 of the row's largest value.
    bound = np.abs(weight).max(axis=1)[None, :] / 16
    assert (np.abs(restored - weight.T) <= bound).all()


@pytest.mark.parametrize("bad", [0.0, np.nan])
def test_quantize_fp8_weight_rejects_zero_rows_or_nonfinite(bad):
    weight = np.ones((4, 4), dtype=np.float32)
    weight[1] = bad
    with pytest.raises(ValueError, match="bros FP8 weight"):
        quantize_fp8_weight(weight)


def test_calibration_pages_fit_normalized_boxes():
    assert len(PAGES) >= 8
    for lines in PAGES:
        words, boxes = page_words(lines)
        assert len(words) == len(boxes) >= 20
        for left, top, right, bottom in boxes:
            assert 0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0


def test_calibration_inputs_frame_and_fill_the_capacity(tmp_path):
    root, _ = _vocab_dir(tmp_path)
    capacity = 64
    requests = calibration_inputs(root, capacity)
    assert len(requests) > len(PAGES)
    full = 0
    for tokens, boxes, types in requests:
        assert 3 <= len(tokens) <= capacity and len(boxes) == len(types) == len(tokens)
        assert tokens[0] == 2 and tokens[-1] == 3 and 1 not in tokens  # [CLS] ... [SEP], no [UNK]
        assert boxes[0] == boxes[-1] == [0.0, 0.0, 0.0, 0.0]
        full += len(tokens) == capacity
        assert set(types) <= {0, 1}
    assert full >= 2 and any(1 in types for _, _, types in requests)


def test_calibration_inputs_refuse_unknown_words(tmp_path):
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n")
    with pytest.raises(ValueError, match="not in the vocabulary"):
        calibration_inputs(tmp_path, 64)


def test_input_scales_drop_outliers_and_keep_fc1_with_fc2():
    amax = {f"layer.{i}.{kind}": 10.0 for i in range(4) for kind in GEMMS}
    amax["layer.2.fc2"] = 10.0 * OUTLIER_RATIO * 1.5
    amax["layer.0.fc1"] = 1e-9
    scales = input_scales_from_amax(amax, 4)
    # An fp16 output.dense keeps its layer's intermediate.dense fp16 too.
    assert "layer.2.fc2" not in scales and "layer.2.fc1" not in scales
    assert scales["layer.1.fc1"] == pytest.approx(10.0 / FP8_E4M3_MAX)
    assert scales["layer.0.fc1"] == FP16_MIN_NORMAL
    assert len(scales) == 6
    amax["layer.3.fc1"] = float("nan")
    with pytest.raises(ValueError, match="layer.3.fc1"):
        input_scales_from_amax(amax, 4)


def test_refuses_quantized_checkpoints():
    refuse_quantized_checkpoint({}, {"encoder.layer.0.output.dense.weight": None})
    with pytest.raises(ValueError, match="original float checkpoint"):
        refuse_quantized_checkpoint({"quantization_config": {"quant_method": "fp8"}}, {})
    with pytest.raises(ValueError, match="original float checkpoint"):
        refuse_quantized_checkpoint({}, {"encoder.layer.0.output.dense.input_scale": None})


def test_activation_amax_matches_transformers_hooks(tmp_path):
    import torch

    config, weights, model = _tiny_model()
    root, _ = _vocab_dir(tmp_path)
    requests = calibration_inputs(root, 64)
    ours = activation_amax(config, weights, requests, 64)
    model = model.cuda()
    reference = {}
    hooks = []
    for layer in range(2):
        for stem, kind in (("intermediate.dense", "fc1"), ("output.dense", "fc2")):

            def hook(_module, args, key=f"layer.{layer}.{kind}"):
                reference[key] = max(reference.get(key, 0.0), float(args[0].abs().max()))

            module = model.get_submodule(f"encoder.layer.{layer}.{stem}")
            hooks.append(module.register_forward_pre_hook(hook))
    with torch.inference_mode():
        for tokens, boxes, types in requests:
            pad = 64 - len(tokens)
            model(
                input_ids=torch.tensor([tokens + [0] * pad], device="cuda"),
                bbox=torch.tensor([boxes + [[0.0] * 4] * pad], device="cuda"),
                token_type_ids=torch.tensor([types + [0] * pad], device="cuda"),
                attention_mask=torch.tensor([[1] * len(tokens) + [0] * pad], device="cuda"),
            )
    for handle in hooks:
        handle.remove()
    assert sorted(ours) == sorted(reference)
    for key, value in reference.items():
        assert ours[key] == pytest.approx(value, rel=1e-4)


def test_build_rejects_fp8_outside_fp16(tmp_path):
    with pytest.raises(ValueError, match="needs precision fp16"):
        build(
            BuildRequest(tmp_path, tmp_path / "t.bundle", "bros", TASK, "fp32", quantization="fp8"),
            None,
        )
    with pytest.raises(NotImplementedError, match="quantization='nvfp4'"):
        build(
            BuildRequest(
                tmp_path, tmp_path / "t.bundle", "bros", TASK, "fp16", quantization="nvfp4"
            ),
            None,
        )


def _run(plan, capacity, inputs):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = dict(inputs)
    tensors["token_features"] = torch.empty(1, capacity, 64, device="cuda")
    tensors["pooled_features"] = torch.empty(1, 64, device="cuda")
    for name, value in tensors.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return tensors["token_features"].cpu(), tensors["pooled_features"].cpu()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_tracks_the_fp16_engine(tmp_path):
    import tensorrt as trt
    import torch
    from families.bros.model import compile_engine

    config, weights, _ = _tiny_model(seed=11)
    root, _ = _vocab_dir(tmp_path)
    capacity = 16
    ctx = build_quant_context(config, weights, "fp8", model_dir=root, capacity=capacity)
    assert sorted(ctx.input_scales) == sorted(f"layer.{i}.{k}" for i in range(2) for k in GEMMS)
    assert sorted(ctx.weights) == sorted(
        f"encoder.layer.{i}.{p}" for i in range(2) for k in GEMMS for p in GEMMS[k]
    )
    fp8 = compile_engine(config, weights, cap=capacity, precision="fp16", quant_ctx=ctx)
    fp16 = compile_engine(config, weights, cap=capacity, precision="fp16")
    inspector = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(fp8)
    info = inspector.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "FP8" in info or "Float8" in info
    torch.manual_seed(3)
    corners = torch.rand(1, capacity, 4)
    mask = torch.zeros(1, 1, 1, capacity)
    mask[..., 12:] = -torch.finfo(torch.float32).max
    inputs = dict(
        input_ids=torch.randint(5, 127, (1, capacity), dtype=torch.int32),
        token_type_ids=torch.zeros(1, capacity, dtype=torch.int32),
        bbox=torch.cat(
            (
                corners[..., :2].minimum(corners[..., 2:]),
                corners[..., :2].maximum(corners[..., 2:]),
            ),
            -1,
        ),
        attention_mask=mask,
    )
    inputs = {name: value.cuda() for name, value in inputs.items()}
    quantized = _run(fp8, capacity, inputs)
    reference = _run(fp16, capacity, inputs)
    for got, want in zip(quantized, reference):
        got, want = got.reshape(-1, 64)[:12], want.reshape(-1, 64)[:12]
        assert torch.isfinite(got).all()
        cosine = torch.nn.functional.cosine_similarity(got, want, dim=-1)
        assert float(cosine.min()) > 0.99
