# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Zamba decoder."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.zamba import calibrate_scales, quantization
from families.zamba.config import read_config

from .test_checkpoint_contract import checkpoint_config


def _bf16_bits(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return (array.view(np.uint32) >> 16).astype(np.uint16)


def _entry(cfg, norm, value=0.5):
    return {
        "final_norm_head": quantization.final_norm_head(norm),
        "scales": {name: value for name in quantization.scale_names(cfg)},
    }


def test_recipe_names_every_projection_pass():
    cfg = read_config(checkpoint_config(), 128)
    names = quantization.scale_names(cfg)
    hybrid = len(cfg.hybrid_layer_ids)
    assert len(names) == len(set(names)) == 2 * len(cfg.block_types) + hybrid * 8
    assert names[:2] == ["layer.0.in_proj", "layer.0.out_proj"]
    assert "hybrid.12.down_proj" in names and "hybrid.13.q_proj" not in names
    assert "layer.73.linear" in names and "layer.72.linear" not in names


def test_committed_scales_cover_the_pinned_checkpoint():
    cfg = read_config(checkpoint_config(), 128)
    path = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table[quantization.scale_key(cfg)]
    assert set(entry["scales"]) == set(quantization.scale_names(cfg))
    assert len(entry["final_norm_head"]) == quantization.IDENTITY_VALUES
    values = [value for value in entry["scales"].values() if value is not None]
    assert values and all(np.isfinite(value) and value > 0 for value in values)
    # Calibration keeps the outlier Mamba output projections of the last layers BF16.
    assert sum(value is None for value in entry["scales"].values()) <= 8


def test_weight_quantization_round_trip_and_floor():
    rng = np.random.default_rng(3)
    weight = rng.normal(size=(32, 48)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(_bf16_bits(weight))
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    bf16 = quantization._float32(_bf16_bits(weight))
    assert scale == pytest.approx(np.abs(bf16).max() / 448.0)
    import torch

    decoded = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    assert np.all(np.abs(decoded - bf16) <= np.abs(bf16) * 2.0**-4 + scale * 2.0**-9)
    _, zero_scale = quantization.quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert zero_scale == quantization.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        quantization.quantize_fp8_weight(np.full((2, 16), np.inf, np.float32))


def test_recipe_reads_scales_and_skips_null(tmp_path):
    cfg = read_config(checkpoint_config(), 128)
    norm = np.linspace(0.5, 1.5, cfg.width, dtype=np.float32)
    entry = _entry(cfg, _bf16_bits(norm))
    entry["scales"]["layer.75.out_proj"] = None
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")
    quant = quantization.decoder_quantization(cfg, _bf16_bits(norm), "fp8", path)
    assert quant.quantized("hybrid.0.q_proj") and quant.quantized("layer.74.out_proj")
    assert not quant.quantized("layer.75.out_proj")
    assert len(quant.input_scales) == len(quantization.scale_names(cfg)) - 1


def test_recipe_refuses_other_checkpoints_and_bad_scales(tmp_path):
    cfg = read_config(checkpoint_config(), 128)
    norm = np.ones(cfg.width, dtype=np.float32)
    path = tmp_path / "scales.json"

    def write(entry):
        path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")

    write(_entry(cfg, norm))
    with pytest.raises(NotImplementedError, match="calibrate_scales.py"):
        quantization.decoder_quantization(cfg, norm * 2, "fp8", path)
    with pytest.raises(ValueError, match="none or fp8"):
        quantization.decoder_quantization(cfg, norm, "nvfp4", path)
    for bad in (0.0, -1.0, float("nan"), True, "0.1"):
        entry = _entry(cfg, norm)
        entry["scales"]["hybrid.3.v_proj"] = bad
        write(entry)
        with pytest.raises(ValueError, match="finite and positive"):
            quantization.decoder_quantization(cfg, norm, "fp8", path)
    entry = _entry(cfg, norm)
    del entry["scales"]["layer.2.linear"]
    write(entry)
    with pytest.raises(ValueError, match="no entry for layer.2.linear"):
        quantization.decoder_quantization(cfg, norm, "fp8", path)
    other = read_config({**checkpoint_config(), "hidden_size": 3584}, 128)
    with pytest.raises(NotImplementedError, match="zamba-h3584"):
        quantization.decoder_quantization(other, np.ones(3584, np.float32), "fp8", path)


def test_model_accepts_only_none_and_fp8():
    from families.zamba import model

    request = SimpleNamespace(
        task="text_continuation",
        backend="trt",
        dynamic_kv_cache=False,
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        graph_transform=None,
        mtp_seq_len=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
    )
    with pytest.raises(ValueError, match="quantization none or fp8"):
        model.build(request, None)


def test_calibration_names_and_outliers():
    name = calibrate_scales.projection_name
    assert name("model.layers.0.mamba.in_proj", None) == "layer.0.in_proj"
    assert name("model.layers.7.mamba_decoder.mamba.out_proj", 1) == "layer.7.out_proj"
    assert name("model.layers.7.linear", 1) == "layer.7.linear"
    assert name("model.layers.2.shared_transf.self_attn.q_proj", 0) == "hybrid.0.q_proj"
    assert name("model.layers.7.shared_transf.feed_forward.down_proj", 1) == "hybrid.1.down_proj"
    assert name("model.layers.2.shared_transf.self_attn.q_proj", None) is None
    for skipped in (
        "model.layers.0.mamba.x_proj",
        "model.layers.0.mamba.in_proj.weight",
        "model.layers.7.mamba_decoder.mamba",
        "lm_head",
        "model.embed_tokens",
    ):
        assert name(skipped, 0) is None
    scales = {f"layer.{i}.out_proj": 1.0 for i in range(9)}
    scales["layer.9.out_proj"] = 25.0
    scales["hybrid.0.q_proj"] = 3.0
    dropped = calibrate_scales.drop_outliers(scales)
    assert dropped["layer.9.out_proj"] is None and dropped["layer.8.out_proj"] == 1.0
    assert dropped["hybrid.0.q_proj"] == 3.0


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_projections(tmp_path):
    import tensorrt as trt
    import torch
    from transformers import ZambaConfig, ZambaForCausalLM

    from families.zamba.config import read_json, tensor_shapes
    from families.zamba.graph import build_engine
    from families.zamba.weights import load_weights

    from .test_tokenizer import _tokenizer

    tokenizer_json = json.dumps(_tokenizer())
    from tokenizers import Tokenizer

    vocab = Tokenizer.from_str(tokenizer_json).get_vocab_size()
    config = ZambaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        # Transformers ties the shared transformer to its copy in layer 2, as in Zamba-7B-v1.
        num_hidden_layers=6,
        attn_layer_offset=2,
        attn_layer_period=3,
        mamba_expand=2,
        mamba_d_state=4,
        mamba_d_conv=4,
        mamba_dt_rank=4,
        n_mamba_heads=2,
        max_position_embeddings=64,
        use_mamba_kernels=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        ZambaForCausalLM(config).eval().to(dtype=torch.bfloat16).save_pretrained(tmp_path)
    (tmp_path / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")
    cfg = read_config(read_json(tmp_path / "config.json"), 64)
    assert len(cfg.hybrid_layer_ids) == 2

    scales_path = tmp_path / "scales.json"
    samples = [{"text": "The quick brown fox jumps over the lazy dog. " * 4}]
    entry, raw = calibrate_scales.calibrate(tmp_path, samples, 64, scales_path)
    assert set(raw) == set(quantization.scale_names(cfg))

    weights = load_weights(tmp_path, tensor_shapes(cfg))
    quant = quantization.decoder_quantization(
        cfg, weights["model.final_layernorm.weight"], "fp8", scales_path
    )
    assert len(quant.input_scales) == sum(value is not None for value in entry["scales"].values())
    plan = build_engine(cfg, weights, False, quant)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "e4m3" in info.lower()
    # Both runs of the shared transformer read one FP8 weight per projection.
    shared = [name for name in quant._weights if ".shared_transf." in name]
    assert shared and len(shared) <= len(quantization.SHARED_STEMS)
    assert all(name.startswith("model.layers.2.shared_transf.") for name in shared)
