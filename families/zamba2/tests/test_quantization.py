# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Zamba2 decoder."""

import json
from pathlib import Path

import numpy as np
import pytest

from families.zamba2 import calibrate_scales, quantization
from families.zamba2.config import read_config

from .test_config import _zamba2_7b_raw


def _bf16_bits(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return (array.view(np.uint32) >> 16).astype(np.uint16)


def _entry(cfg, norm, value=0.5):
    return {
        "final_norm_head": quantization.final_norm_head(norm),
        "scales": {name: value for name in quantization.scale_names(cfg)},
    }


def test_recipe_names_every_projection_pass():
    cfg = read_config(_zamba2_7b_raw(), 128)
    names = quantization.scale_names(cfg)
    assert len(names) == len(set(names)) == 2 * cfg.layers + cfg.num_hybrid_layers * 7 == 253
    assert names[:2] == ["layer.0.in_proj", "layer.0.out_proj"]
    assert "hybrid.12.gate_up_proj" in names and "hybrid.13.q_proj" not in names
    assert "layer.77.linear" in names and "layer.76.linear" not in names


def test_committed_scales_cover_the_pinned_checkpoint():
    cfg = read_config(_zamba2_7b_raw(), 128)
    path = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table[quantization.scale_key(cfg)]
    assert set(entry["scales"]) == set(quantization.scale_names(cfg))
    assert len(entry["final_norm_head"]) == quantization.IDENTITY_VALUES
    values = [value for value in entry["scales"].values() if value is not None]
    assert values and all(np.isfinite(value) and value > 0 for value in values)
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
    cfg = read_config(_zamba2_7b_raw(), 128)
    norm = _bf16_bits(np.linspace(0.5, 1.5, cfg.width, dtype=np.float32))
    entry = _entry(cfg, norm)
    entry["scales"]["layer.80.out_proj"] = None
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")
    quant = quantization.decoder_quantization(cfg, norm, "fp8", path)
    assert quant.quantized("hybrid.0.gate_up_proj") and quant.quantized("layer.79.out_proj")
    assert not quant.quantized("layer.80.out_proj")
    assert len(quant.input_scales) == len(quantization.scale_names(cfg)) - 1


def test_recipe_refuses_other_checkpoints_and_bad_scales(tmp_path):
    cfg = read_config(_zamba2_7b_raw(), 128)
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
    del entry["scales"]["layer.6.linear"]
    write(entry)
    with pytest.raises(ValueError, match="no entry for layer.6.linear"):
        quantization.decoder_quantization(cfg, norm, "fp8", path)
    other_raw = {**_zamba2_7b_raw(), "intermediate_size": 10240, "ffn_hidden_size": 10240}
    other = read_config(other_raw, 128)
    with pytest.raises(NotImplementedError, match="zamba2-h3584-l81-i10240"):
        quantization.decoder_quantization(other, norm, "fp8", path)


def test_calibration_names_and_outliers():
    name = calibrate_scales.projection_name
    assert name("model.layers.0.mamba.in_proj", None) == "layer.0.in_proj"
    assert name("model.layers.6.mamba_decoder.mamba.out_proj", 0) == "layer.6.out_proj"
    assert name("model.layers.6.linear", 0) == "layer.6.linear"
    assert name("model.layers.6.shared_transformer.self_attn.q_proj", 0) == "hybrid.0.q_proj"
    assert (
        name("model.layers.11.shared_transformer.feed_forward.gate_up_proj", 1)
        == "hybrid.1.gate_up_proj"
    )
    assert name("model.layers.6.shared_transformer.self_attn.q_proj", None) is None
    for skipped in (
        "model.layers.6.shared_transformer.feed_forward.gate_up_proj_adapter_list.0.0",
        "model.layers.0.mamba.in_proj.weight",
        "model.layers.6.mamba_decoder.mamba",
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
def test_tiny_fp8_engine_matches_transformers(tmp_path):
    import tensorrt as trt
    import torch
    from transformers import Zamba2Config, Zamba2ForCausalLM

    from families.zamba2.config import tensor_shapes
    from families.zamba2.graph import build_engine

    raw = {
        "model_type": "zamba2",
        "architectures": ["Zamba2ForCausalLM"],
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 6,
        "layers_block_type": ["mamba", "hybrid", "mamba", "hybrid", "mamba", "hybrid"],
        "num_mem_blocks": 2,
        "adapter_rank": 8,
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_ngroups": 2,
        "n_mamba_heads": 4,
        "max_position_embeddings": 96,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "time_step_min": 0.001,
        "use_mem_rope": True,
        "tie_word_embeddings": True,
    }
    cfg = read_config(raw, 96)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        hf_model = Zamba2ForCausalLM(Zamba2Config(**raw))
    hf_model = hf_model.to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for parameter in hf_model.parameters():
            parameter.mul_(0.1)
    hf_model.tie_weights()
    state = hf_model.state_dict()
    weights = {
        name: state[name].contiguous().view(torch.uint16).cpu().numpy()
        for name in tensor_shapes(cfg)
    }

    prompt = [1] + [(i * 13 + 5) % 120 + 3 for i in range(23)]
    scales = calibrate_scales.record_scales(hf_model, cfg, [prompt])
    assert set(scales) == set(quantization.scale_names(cfg))
    # Runs 0 and 2 share block 0 but see different inputs.
    stems = quantization.SHARED_STEMS
    assert any(scales[f"hybrid.0.{stem}"] != scales[f"hybrid.2.{stem}"] for stem in stems)
    norm = weights["model.final_layernorm.weight"]
    path = tmp_path / "scales.json"
    entry = {"final_norm_head": quantization.final_norm_head(norm), "scales": scales}
    path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")
    quant = quantization.decoder_quantization(cfg, norm, "fp8", path)
    assert len(quant.input_scales) == len(scales)

    plan = build_engine(cfg, weights, False, quant)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info or "e4m3" in info.lower()
    # The three runs of two shared blocks read one FP8 weight per block and projection.
    shared = sorted(name for name in quant._weights if ".shared_transformer." in name)
    assert len(shared) == 2 * len(quantization.SHARED_STEMS)
    assert {name.split(".")[2] for name in shared} == {"1", "3"}

    # One prefill of the prompt (profile 0) against Transformers BF16.
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    assert context.set_optimization_profile_async(0, stream.cuda_stream)
    count = len(prompt)
    active = (count + 31) // 32 * 32
    tensors = {
        "token_id": torch.tensor(prompt, dtype=torch.int32, device="cuda"),
        "position_id": torch.arange(count, dtype=torch.int32, device="cuda"),
        "cache_write_indices": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "key_value_lengths": torch.tensor([count], dtype=torch.int32, device="cuda"),
        "key_positions": torch.arange(active, dtype=torch.int32, device="cuda"),
        "is_cached_decode": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "logits": torch.empty((1, cfg.vocab), dtype=torch.float32, device="cuda"),
    }
    kv_shape = (1, cfg.kv_heads, cfg.capacity, cfg.head_dim)
    for hybrid in range(cfg.num_hybrid_layers):
        for kind in ("k", "v"):
            cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device="cuda")
            tensors[f"cache_{kind}_{hybrid}"] = tensors[f"present_{kind}_{hybrid}"] = cache
    for layer in range(cfg.layers):
        for name, shape, dtype in (
            ("conv", (cfg.conv_dim, cfg.mamba_d_conv), torch.bfloat16),
            ("ssm", (cfg.n_mamba_heads, cfg.mamba_headdim, cfg.mamba_d_state), torch.float32),
        ):
            tensors[f"{name}_state_{layer}"] = torch.zeros(shape, dtype=dtype, device="cuda")
            tensors[f"present_{name}_{layer}"] = torch.zeros(shape, dtype=dtype, device="cuda")
    for name in ("token_id", "position_id", "key_positions"):
        assert context.set_input_shape(name, tuple(tensors[name].shape))
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream.wait_stream(torch.cuda.current_stream())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    with torch.inference_mode():
        expected = hf_model(torch.tensor([prompt], device="cuda")).logits[0, -1].float()
    actual = tensors["logits"][0]
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
    assert cosine > 0.99, cosine
