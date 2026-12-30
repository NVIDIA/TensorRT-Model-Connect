# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Dory2.0 decoder projections."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.dory2 import calibrate_scales, quantization
from families.dory2.config import Dory2Config
from families.dory2.tests.synthetic import make_synthetic_checkpoint
from families.dory2.tests.test_dory2 import (
    _read_bundle_sections,
    _run_trt_stage_logits,
    _runtime_root,
)


# Layer kinds of the 4B checkpoint: G Gated DeltaProduct, A attention, M MLP.
_LAYER_CODES_4B = "GMGMGAM" * 5 + "GMGMGMGAM" + "GMGMGMGM"
_KINDS = {"G": "linear_attention", "A": "full_attention", "M": "mlp"}


def _dory2_4b() -> Dory2Config:
    """The model config of nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16."""
    return Dory2Config.from_dict(
        {
            "model_type": "dory2",
            "architectures": ["Dory2ForCausalLM"],
            "tie_word_embeddings": False,
            "hidden_act": "relu2",
            "vocab_size": 131072,
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-05,
            "eos_token_id": 11,
            "num_hidden_layers": 52,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "linear_num_value_heads": 96,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "n_input_layers": 14,
            "n_recurrent_layers": 24,
            "n_output_layers": 14,
            "n_recurrent_loops": 4,
            "loop_conditioning_hidden_size": 256,
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": 256,
            "loop_input_mixing": True,
            "layer_types": [_KINDS[code] for code in _LAYER_CODES_4B],
        }
    )


def _entry(cfg: Dory2Config, norm, value=0.5) -> dict:
    return {
        "final_norm_head": quantization.final_norm_head(norm),
        "scales": {name: value for name in quantization.scale_names(cfg)},
    }


def test_recipe_names_every_projection():
    cfg = _dory2_4b()
    names = quantization.scale_names(cfg)
    kinds = [cfg.layer_types.count(kind) for kind in ("linear_attention", "full_attention", "mlp")]
    assert kinds == [23, 6, 23]
    assert len(names) == len(set(names)) == 23 * 5 + 6 * 4 + 23 * 2 == 185
    assert names[:5] == [
        f"model.layers.0.mixer.{stem}"
        for stem in ("z_proj", "v_proj", "k_proj", "q_proj", "out_proj")
    ]
    assert "model.layers.5.mixer.o_proj" in names and "model.layers.1.mixer.down_proj" in names
    assert not any(
        stem in name for name in names for stem in ("a_proj", "b_proj", "loop_conditioning")
    )


def test_committed_scales_cover_the_pinned_checkpoint():
    cfg = _dory2_4b()
    path = Path(quantization.__file__).with_name(quantization.ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table[quantization.scale_key(cfg)]
    assert quantization.scale_key(cfg) == "dory2-h3072-l52-i12288"
    assert set(entry["scales"]) == set(quantization.scale_names(cfg))
    assert len(entry["final_norm_head"]) == quantization.IDENTITY_VALUES
    values = [value for value in entry["scales"].values() if value is not None]
    assert values and all(np.isfinite(value) and value > 0 for value in values)
    assert sum(value is None for value in entry["scales"].values()) <= 8


def test_weight_quantization_round_trip_and_floor():
    rng = np.random.default_rng(3)
    weight = rng.normal(size=(32, 48)).astype(np.float32).astype(ml_dtypes.bfloat16)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    values = weight.astype(np.float32)
    assert scale == pytest.approx(np.abs(values).max() / 448.0)
    decoded = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    assert np.all(np.abs(decoded - values) <= np.abs(values) * 2.0**-4 + scale * 2.0**-9)
    bits = (values.view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(quantization.quantize_fp8_weight(bits)[0], packed)
    _, zero_scale = quantization.quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert zero_scale == quantization.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="nonfinite"):
        quantization.quantize_fp8_weight(np.full((2, 16), np.inf, np.float32))


def test_recipe_reads_scales_and_skips_null(tmp_path):
    cfg = _dory2_4b()
    norm = np.linspace(0.5, 1.5, cfg.hidden_size, dtype=np.float32).astype(ml_dtypes.bfloat16)
    entry = _entry(cfg, norm)
    entry["scales"]["model.layers.51.mixer.down_proj"] = None
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")
    quant = quantization.decoder_quantization(cfg, norm, "fp8", path)
    assert quant.quantized("model.layers.0.mixer.z_proj") and quant.quantized(
        "model.layers.5.mixer.o_proj"
    )
    assert not quant.quantized("model.layers.51.mixer.down_proj")
    assert not quant.quantized("model.layers.0.mixer.a_proj")
    assert len(quant.input_scales) == len(quantization.scale_names(cfg)) - 1


def test_recipe_refuses_other_checkpoints_and_bad_scales(tmp_path):
    cfg = _dory2_4b()
    norm = np.ones(cfg.hidden_size, dtype=np.float32)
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
        entry["scales"]["model.layers.12.mixer.v_proj"] = bad
        write(entry)
        with pytest.raises(ValueError, match="finite and positive"):
            quantization.decoder_quantization(cfg, norm, "fp8", path)
    entry = _entry(cfg, norm)
    del entry["scales"]["model.layers.7.mixer.out_proj"]
    write(entry)
    with pytest.raises(ValueError, match="no entry for model.layers.7.mixer.out_proj"):
        quantization.decoder_quantization(cfg, norm, "fp8", path)
    other = Dory2Config(**{**cfg.__dict__, "intermediate_size": 8192})
    with pytest.raises(NotImplementedError, match="dory2-h3072-l52-i8192"):
        quantization.decoder_quantization(other, norm, "fp8", path)


def test_calibration_outliers_and_loop_counts():
    scales = {f"model.layers.{i}.mixer.down_proj": 1.0 for i in range(9)}
    scales["model.layers.9.mixer.down_proj"] = 25.0
    # A Gated DeltaProduct q_proj (its layer has a z_proj) and an attention q_proj are
    # separate kinds: the larger attention input is not an outlier of the other kind.
    for layer in range(4):
        scales[f"model.layers.{20 + layer}.mixer.z_proj"] = 1.0
        scales[f"model.layers.{20 + layer}.mixer.q_proj"] = 1.0
    scales["model.layers.30.mixer.q_proj"] = 30.0
    dropped = calibrate_scales.drop_outliers(scales)
    assert dropped["model.layers.9.mixer.down_proj"] is None
    assert dropped["model.layers.8.mixer.down_proj"] == 1.0
    assert dropped["model.layers.30.mixer.q_proj"] == 30.0
    assert calibrate_scales.loop_counts(6, 4) == [1, 2, 3, 4, 1, 2]


def test_calibration_records_every_projection(tmp_path):
    from families.dory2.tests.pytorch_reference import Dory2PyTorchReference

    make_synthetic_checkpoint(tmp_path / "ckpt")
    reference = Dory2PyTorchReference(tmp_path / "ckpt", device="cpu")
    cfg = Dory2Config.from_dict(reference.cfg)
    scales = calibrate_scales.record_scales(reference, [[5, 9, 30, 41, 7], [12, 3]])
    assert set(scales) == set(quantization.scale_names(cfg))
    assert all(value > 0 for value in scales.values())
    # The shared recurrent block keeps one scale per projection over all loops.
    assert "model.layers.3.mixer.out_proj" in scales and "model.layers.8.mixer.o_proj" in scales


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_bundle_matches_pytorch(tmp_path, monkeypatch):
    root = _runtime_root()
    if root is None:
        pytest.skip("Native libtrtmc_model_dory2.so is not built")
    import tensorrt as trt
    import torch

    from families.dory2.native_kernels import ensure_gdp_kernels
    from families.dory2.tests.pytorch_reference import Dory2PyTorchReference
    from tensorrt_model_connect.build import BuildRequest, build

    ckpt = tmp_path / "ckpt"
    cfg, weights = make_synthetic_checkpoint(ckpt, seed=23, max_position_embeddings=64)
    reference = Dory2PyTorchReference(ckpt, device="cuda")
    prompt = [5, 9, 30, 41, 7, 12, 3, 60, 77, 101, 13, 42]
    scales = calibrate_scales.record_scales(reference, [prompt, prompt[:5]])
    path = tmp_path / "scales.json"
    entry = {
        "final_norm_head": quantization.final_norm_head(weights["model.norm_f.weight"]),
        "scales": scales,
    }
    path.write_text(json.dumps({quantization.scale_key(cfg): entry}), encoding="utf-8")
    monkeypatch.setattr(
        quantization,
        "decoder_quantization",
        functools.partial(quantization.decoder_quantization, path=path),
    )
    bundle = tmp_path / "dory2-fp8.bundle"
    build(
        BuildRequest(
            model_dir=ckpt,
            output_path=bundle,
            family="dory2",
            task="text_continuation",
            precision="bf16",
            quantization="fp8",
            max_sequence_length=48,
        )
    )
    sections = _read_bundle_sections(bundle)

    ensure_gdp_kernels()
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    for stage in ("input", "recurrent", "output"):
        engine = runtime.deserialize_cuda_engine(sections[f"{stage}.plan"])
        info = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        assert "fp8" in info.lower() or "e4m3" in info.lower(), stage

    for num_loops in (1, 4):
        logits, _ = _run_trt_stage_logits(sections, prompt, num_loops=num_loops, decode_steps=0)
        with torch.inference_mode():
            expected = reference.forward_logits(prompt, reference.init_caches(num_loops), num_loops)
        actual = logits[0].float()
        expected = expected[0].float().cpu()
        assert torch.isfinite(actual).all()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
        # FP8 noise of a random tiny model (0.989 at one loop on B200); a broken FP8 path gives ~0.
        assert cosine > 0.97, (num_loops, cosine)
