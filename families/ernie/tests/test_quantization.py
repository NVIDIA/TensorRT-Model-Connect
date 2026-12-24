# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ERNIE encoder FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.ernie import calibrate_fp8_scales as calibration  # noqa: E402
from families.ernie import model  # noqa: E402
from families.ernie import quantization as quant  # noqa: E402
from tensorrt_model_connect import BuildRequest  # noqa: E402
from tools.variant_coverage import covers_variant  # noqa: E402

MANIFEST = Path(__file__).parent / "manifests" / "text2vec-base-chinese-paraphrase-fp8.json"


def _config(**overrides) -> model.ErnieConfig:
    values = {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "vocab_size": 40000,
        "max_position_embeddings": 2048,
        "type_vocab_size": 4,
        "pad_token_id": 0,
        "layer_norm_eps": 1e-5,
        "use_task_id": True,
        "task_type_vocab_size": 3,
        "default_max_sequence_length": 512,
    }
    values.update(overrides)
    return model.ErnieConfig(**values)


def test_scale_file_covers_the_tested_checkpoint():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["quantization"] == "fp8" and manifest["precision"] == "fp16"
    scales = quant.load_activation_scales(_config())
    assert len(scales) == 12 * len(quant.PROJECTIONS)
    assert all(0 < value < 1 for value in scales.values())
    assert set(scales) == {
        f"encoder.layer.{layer}.{projection}"
        for layer in range(12)
        for projection in ("intermediate.dense", "output.dense")
    }


def test_scale_key_and_projection_names():
    assert quant.scale_key(_config()) == "ernie-h768-l12-i3072-v40000"
    assert quant.projection_name(3, "output.dense") == "encoder.layer.3.output.dense"


def test_load_activation_scales_refusals():
    cfg = _config(num_hidden_layers=1)
    key = quant.scale_key(cfg)
    entries = {"encoder.layer.0.intermediate.dense": 0.1, "encoder.layer.0.output.dense": 0.2}
    assert quant.load_activation_scales(cfg, {key: entries}) == entries
    # A null entry stays fp16; all null matches nothing.
    kept = quant.load_activation_scales(
        cfg, {key: {**entries, "encoder.layer.0.output.dense": None}}
    )
    assert kept == {"encoder.layer.0.intermediate.dense": 0.1}
    with pytest.raises(RuntimeError, match="matched no projection"):
        quant.load_activation_scales(cfg, {key: dict.fromkeys(entries)})
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quant.load_activation_scales(cfg, {})
    with pytest.raises(ValueError, match="has no entry"):
        quant.load_activation_scales(cfg, {key: {"encoder.layer.0.intermediate.dense": 0.1}})
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError, match="finite and positive"):
            quant.load_activation_scales(
                cfg, {key: {**entries, "encoder.layer.0.output.dense": bad}}
            )


def test_quantize_fp8_weight_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(32, 16)).astype(np.float32)
    packed, scale = quant.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2^-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-6)
    for bad in (np.zeros((2, 2), np.float32), np.ones(4, np.float32), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            quant.quantize_fp8_weight(bad)


def test_split_outlier_scales():
    scales = {f"encoder.layer.{i}.output.dense": 0.1 for i in range(5)}
    scales["encoder.layer.4.output.dense"] = 2.5
    scales["encoder.layer.0.intermediate.dense"] = 3.0
    kept, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["encoder.layer.4.output.dense"]
    assert "encoder.layer.0.intermediate.dense" in kept


def test_rejects_quantized_checkpoint(tmp_path):
    quant.reject_quantized_checkpoint({}, tmp_path)
    with pytest.raises(ValueError, match="already quantized"):
        quant.reject_quantized_checkpoint(
            {"quantization_config": {"quant_method": "fp8"}}, tmp_path
        )
    (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        quant.reject_quantized_checkpoint({}, tmp_path)


@pytest.mark.parametrize(
    ("options", "exc_type", "error"),
    [
        ({"quantization": "fp8"}, ValueError, "quantization=fp8 requires precision fp16"),
        ({"quantization": "nvfp4", "precision": "fp16"}, NotImplementedError, "must be one of"),
        ({"quantization": "int8", "precision": "fp16"}, NotImplementedError, "must be one of"),
    ],
)
def test_build_rejects_unsupported_quantization(tmp_path, options, exc_type, error):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "ernie", "text_to_embedding", "fp32")
    with pytest.raises(exc_type, match=error):
        model.build(replace(request, **options), None)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_tracks_pytorch(tmp_path):
    import tensorrt as trt
    import torch
    from safetensors.numpy import save_file
    from transformers import ErnieConfig as HfErnieConfig
    from transformers import ErnieModel

    assert torch.cuda.is_available(), "GPU test requires CUDA"
    torch.manual_seed(0)
    hf_cfg = HfErnieConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=4,
        use_task_id=True,
        task_type_vocab_size=3,
    )
    reference = ErnieModel(hf_cfg).eval()
    (tmp_path / "config.json").write_text(
        json.dumps({**hf_cfg.to_dict(), "architectures": ["ErnieModel"]}), encoding="utf-8"
    )
    save_file(
        {k: v.detach().numpy() for k, v in reference.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    cfg = model._read_config(tmp_path)
    ids = torch.tensor([[1, 5, 9, 17, 33, 2]])
    amax: dict[str, float] = {}
    for name, module in reference.named_modules():
        if re.fullmatch(r"encoder\.layer\.\d+\.(intermediate|output)\.dense", name):
            module.register_forward_pre_hook(
                lambda mod, args, name=name: amax.__setitem__(name, float(args[0].abs().max()))
            )
    with torch.inference_mode():
        expected = reference(input_ids=ids).last_hidden_state[0].numpy()
    scales = {name: value / 448.0 for name, value in amax.items()}
    assert len(scales) == 2 * len(quant.PROJECTIONS)

    with ExitStack() as stack:
        weights = model._WeightStore.open(stack, tmp_path)
        plan = model._build_engine(cfg, weights, 16, False, "fp16", scales)
        with pytest.raises(ValueError, match="requires precision fp16"):
            model._build_engine(cfg, weights, 16, False, "fp32", scales)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    assert "FP8" in json.dumps(layers), "the plan has no FP8 layer"
    context = engine.create_execution_context()
    ids_gpu = ids[0].to(torch.int32).cuda()
    hidden = torch.empty((ids.shape[1], 64), dtype=torch.float32, device="cuda")
    pooled = torch.empty((1, 64), dtype=torch.float32, device="cuda")
    assert context.set_input_shape("input_ids", (ids.shape[1],))
    context.set_tensor_address("input_ids", ids_gpu.data_ptr())
    context.set_tensor_address("last_hidden_state", hidden.data_ptr())
    context.set_tensor_address("pooler_output", pooled.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = hidden.cpu().numpy()
    assert np.isfinite(actual).all()
    cosine = np.sum(actual * expected, axis=1) / (
        np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    )
    assert cosine.min() > 0.99, cosine
