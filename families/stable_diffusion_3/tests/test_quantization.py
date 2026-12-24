# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SD3 MMDiT FP8: recipe, packaged scales, weight scale, graph selection, rejected builds."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ml_dtypes")

from families.stable_diffusion_3 import calibrate_scales  # noqa: E402
from families.stable_diffusion_3 import quantization as q  # noqa: E402
from families.stable_diffusion_3.config import _check_transformer  # noqa: E402

_SD35_MEDIUM_CONFIG = {
    "num_attention_heads": 24,
    "attention_head_dim": 64,
    "num_layers": 24,
    "dual_attention_layers": list(range(13)),
    "qk_norm": "rms_norm",
    "caption_projection_dim": 1536,
    "in_channels": 16,
    "out_channels": 16,
    "pos_embed_max_size": 384,
    "patch_size": 2,
    "joint_attention_dim": 4096,
    "pooled_projection_dim": 2048,
}
_TINY_CONFIG = {
    "num_attention_heads": 4,
    "attention_head_dim": 64,
    "num_layers": 3,
    "dual_attention_layers": [0],
    "qk_norm": "rms_norm",
    "caption_projection_dim": 256,
    "in_channels": 16,
    "out_channels": 16,
    "pos_embed_max_size": 16,
    "patch_size": 2,
    "joint_attention_dim": 64,
    "pooled_projection_dim": 32,
}
SD35_MEDIUM = _check_transformer(_SD35_MEDIUM_CONFIG)
TINY = _check_transformer(_TINY_CONFIG)


def _weights(seed: int = 0, **extra) -> dict:
    rng = np.random.default_rng(seed)
    tensors = {
        "pos_embed.proj.weight": rng.standard_normal((32, 16, 2, 2)).astype(np.float32),
        "proj_out.weight": rng.standard_normal((64, 32)).astype(np.float32),
    }
    tensors.update(extra)
    return tensors


def _scales(cfg, value=0.01) -> dict:
    return dict.fromkeys(q.projection_names(cfg), value)


# ---------------------------------------------------------------- recipe


def test_fp8_recipe_is_the_image_feed_forward_of_every_block() -> None:
    names = q.projection_names(SD35_MEDIUM)
    assert len(names) == len(set(names)) == 24 * 2 == 48
    assert {q.projection_kind(name) for name in names} == {"ff.net.0.proj", "ff.net.2"}
    assert {int(name.split(".")[1]) for name in names} == set(range(24))
    # Attention projections, the text stream and the attention outputs stay BF16.
    assert not [name for name in names if "attn" in name or "ff_context" in name]


def test_quantized_projections_follow_the_recipe() -> None:
    scales = _scales(SD35_MEDIUM)
    dropped = "transformer_blocks.3.ff.net.2"
    scales[dropped] = None
    result = q.quantized_projections("fp8", SD35_MEDIUM, _weights(), scales)
    assert dropped not in result and len(result) == 47
    assert set(result.values()) == {0.01}


@pytest.mark.parametrize("quantization", ["int8", "nvfp4"])
def test_unknown_quantization_is_rejected(quantization: str) -> None:
    with pytest.raises(ValueError, match="must be fp8"):
        q.quantized_projections(quantization, SD35_MEDIUM, _weights(), _scales(SD35_MEDIUM))


@pytest.mark.parametrize(
    "extra",
    [
        {"transformer_blocks.0.attn.to_q.weight_scale": np.ones(1, np.float32)},
        {"transformer_blocks.0.attn.to_q.input_scale": np.ones(1, np.float32)},
        {"transformer_blocks.0.attn.to_q.weight": np.ones((2, 2), np.uint8)},
    ],
)
def test_an_already_quantized_checkpoint_is_refused(extra: dict) -> None:
    with pytest.raises(ValueError, match="already quantized"):
        q.quantized_projections("fp8", SD35_MEDIUM, _weights(**extra), _scales(SD35_MEDIUM))


def test_fp8_weights_are_refused_by_dtype() -> None:
    import ml_dtypes

    weights = _weights(
        **{"transformer_blocks.0.attn.to_q.weight": np.ones((2, 2), ml_dtypes.float8_e4m3fn)}
    )
    with pytest.raises(ValueError, match="already quantized"):
        q.reject_quantized_checkpoint(weights)


# ---------------------------------------------------------------- scales


def test_packaged_scales_cover_the_sd35_medium_recipe() -> None:
    payload = json.loads(q.SCALES_PATH.read_text(encoding="utf-8"))
    assert payload["model"] == q.model_key(SD35_MEDIUM) == "sd3-l24-d1536-x13-qrms_norm"
    assert len(payload["weight_abs_sums"]) == 2 and all(
        value > 0 for value in payload["weight_abs_sums"]
    )
    scales = q.validated_scales(payload["scales"], SD35_MEDIUM)
    values = [value for value in scales.values() if value is not None]
    assert len(scales) == 48 and values
    # Calibrated inputs stay far from the BF16 range and within the outlier rule.
    assert all(1e-3 < value * q.FP8_E4M3_MAX < 1e4 for value in values)


def test_scales_of_another_checkpoint_are_refused(tmp_path: Path) -> None:
    weights = _weights()
    path = tmp_path / "scales.json"
    path.write_text(
        json.dumps(
            {
                "model": q.model_key(SD35_MEDIUM),
                "weight_abs_sums": q.weight_sums(weights),
                "scales": _scales(SD35_MEDIUM),
            }
        )
    )
    assert len(q.load_scales(SD35_MEDIUM, weights, path)) == 48
    with pytest.raises(ValueError, match="calibrate_scales"):
        q.load_scales(SD35_MEDIUM, _weights(seed=1), path)
    with pytest.raises(ValueError, match="calibrate_scales"):
        q.load_scales(TINY, weights, path)


def test_scales_must_cover_exactly_the_recipe() -> None:
    scales = _scales(TINY)
    assert len(q.validated_scales(scales, TINY)) == 3 * 2
    missing = dict(scales)
    missing.pop("transformer_blocks.2.ff.net.2")
    with pytest.raises(ValueError, match="missing"):
        q.validated_scales(missing, TINY)
    with pytest.raises(ValueError, match="unexpected"):
        q.validated_scales({**scales, "transformer_blocks.0.attn.to_out.0": 0.01}, TINY)


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan, True, "0.1"])
def test_scales_must_be_positive_finite_numbers(value) -> None:
    scales = _scales(TINY)
    scales["transformer_blocks.0.ff.net.0.proj"] = value
    with pytest.raises(ValueError, match="positive and finite"):
        q.validated_scales(scales, TINY)


def test_calibration_keeps_outliers_bf16() -> None:
    amax = {f"transformer_blocks.{index}.ff.net.2": 10.0 for index in range(5)}
    amax["transformer_blocks.5.ff.net.2"] = 10.0 * q.OUTLIER_FACTOR + 1
    amax["transformer_blocks.6.ff.net.0.proj"] = 0.0
    scales = calibrate_scales.scales_from_amax(amax)
    assert scales["transformer_blocks.5.ff.net.2"] is None
    assert scales["transformer_blocks.6.ff.net.0.proj"] is None
    assert scales["transformer_blocks.0.ff.net.2"] == pytest.approx(10.0 / 448)


def test_projection_kind_rejects_names_outside_the_blocks() -> None:
    assert q.projection_kind("transformer_blocks.7.ff.net.2") == "ff.net.2"
    with pytest.raises(ValueError, match="block projection"):
        q.projection_kind("context_embedder.weight.x")


# ---------------------------------------------------------------- weights


def test_fp8_weight_scale_is_amax_over_448() -> None:
    weight = np.array([[0.5, -2.0], [1.0, 0.25]], dtype=np.float32)
    data, scale = q.fp8_weight(weight)
    assert scale == pytest.approx(2.0 / 448)
    assert np.allclose(data.astype(np.float32) * scale, weight, rtol=0.07)
    assert float(np.abs(data.astype(np.float32)).max()) == 448.0
    with pytest.raises(ValueError, match="positive finite"):
        q.fp8_weight(np.zeros((2, 2), np.float32))


# ---------------------------------------------------------------- build requests


def _request(**changes):
    fields = {
        "task": "text_to_image",
        "backend": "trt",
        "dynamic_kv_cache": False,
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "video_num_frames": None,
        "quantization": "fp8",
        "fp32_layers": None,
        "mtp_seq_len": None,
        "precision": "bf16",
        "model_dir": "/nonexistent",
        "image_height": 1024,
        "image_width": 1024,
        "max_sequence_length": None,
        "verbose": False,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_unsupported_quantization_is_refused_before_any_file_is_read() -> None:
    from families.stable_diffusion_3.model import build

    for quantization in ("int4", "nvfp4"):
        with pytest.raises(NotImplementedError, match="none or fp8"):
            build(_request(quantization=quantization), writer=None)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"precision": "fp32"}, "needs precision bf16"),
        ({"image_height": 1280}, "calibrated range"),
        ({"image_width": 256}, "calibrated range"),
    ],
)
def test_quantized_builds_need_bf16_and_the_calibrated_sizes(monkeypatch, changes, message) -> None:
    from families.stable_diffusion_3 import model

    monkeypatch.setattr(model.config_module, "default_image_size", lambda _: 1024)
    with pytest.raises(ValueError, match=message):
        model.build(_request(**changes), writer=None)


# ---------------------------------------------------------------- graphs


def _tiny_weights() -> dict:
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    generator = torch.Generator().manual_seed(1)
    model = diffusers.SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=TINY["num_layers"],
        attention_head_dim=TINY["head_dim"],
        num_attention_heads=TINY["num_heads"],
        joint_attention_dim=TINY["joint_attention_dim"],
        caption_projection_dim=TINY["width"],
        pooled_projection_dim=TINY["pooled_projection_dim"],
        pos_embed_max_size=TINY["pos_embed_max_size"],
        dual_attention_layers=tuple(TINY["dual_attention_layers"]),
        qk_norm="rms_norm",
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return {name: value.numpy() for name, value in model.state_dict().items()}


@pytest.fixture(scope="module")
def tiny_weights() -> dict:
    return _tiny_weights()


_LATENT = 8
_TEXT = 6


def _network(weights: dict, quantized: dict | None):
    trt = pytest.importorskip("tensorrt")
    from families.stable_diffusion_3.graph_ops import Graph
    from families.stable_diffusion_3.mmdit_builder import TIMESTEP_CHANNELS, denoise

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    inputs = [
        network.add_input(name, trt.float32, (-1, *shape))
        for name, shape in (
            ("hidden_states", (16, _LATENT, _LATENT)),
            ("encoder_hidden_states", (_TEXT, TINY["joint_attention_dim"])),
            ("pooled_projections", (TINY["pooled_projection_dim"],)),
            ("timestep_proj", (TIMESTEP_CHANNELS,)),
        )
    ]
    graph.output(denoise(graph, *inputs, weights, TINY, _LATENT, _LATENT, quantized), "velocity")
    kinds = [network.get_layer(index).type for index in range(network.num_layers)]
    return trt, network, kinds


def test_graph_quantizes_exactly_the_selected_projections(tiny_weights: dict) -> None:
    spec = q.quantized_projections("fp8", TINY, _weights(), _scales(TINY))
    trt, _, kinds = _network(tiny_weights, spec)
    assert kinds.count(trt.LayerType.QUANTIZE) == len(spec) == 6
    # One Dequantize for the activation and one for the weight of each projection.
    assert kinds.count(trt.LayerType.DEQUANTIZE) == 2 * len(spec)


def test_unquantized_graph_is_unchanged(tiny_weights: dict) -> None:
    trt, network, kinds = _network(tiny_weights, None)
    assert trt.LayerType.QUANTIZE not in kinds and trt.LayerType.DYNAMIC_QUANTIZE not in kinds
    _, empty, empty_kinds = _network(tiny_weights, {})
    assert kinds == empty_kinds and network.num_layers == empty.num_layers


def _engine_output(weights: dict, quantized: dict | None):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    from families.stable_diffusion_3.mmdit_builder import (
        TIMESTEP_CHANNELS,
        build_transformer_engine,
    )

    plan = build_transformer_engine(
        weights,
        TINY,
        latent_h=_LATENT,
        latent_w=_LATENT,
        text_tokens=_TEXT,
        max_batch=2,
        precision="bf16",
        verbose=False,
        quantized=quantized,
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    generator = torch.Generator().manual_seed(5)
    inputs = {
        "hidden_states": torch.randn(2, 16, _LATENT, _LATENT, generator=generator),
        "encoder_hidden_states": torch.randn(
            2, _TEXT, TINY["joint_attention_dim"], generator=generator
        ),
        "pooled_projections": torch.randn(2, TINY["pooled_projection_dim"], generator=generator),
        "timestep_proj": torch.randn(2, TIMESTEP_CHANNELS, generator=generator),
    }
    buffers = {name: value.cuda() for name, value in inputs.items()}
    for name, tensor in buffers.items():
        context.set_input_shape(name, tuple(tensor.shape))
    buffers["velocity"] = torch.empty(2, 16, _LATENT, _LATENT, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["velocity"].cpu()


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engine_runs_close_to_bf16(tiny_weights: dict) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    reference = _engine_output(tiny_weights, None)
    actual = _engine_output(
        tiny_weights, q.quantized_projections("fp8", TINY, _weights(), _scales(TINY, 0.05))
    )
    assert torch.isfinite(actual).all()
    error = float((actual - reference).norm() / reference.norm())
    print(f"tiny fp8 relative L2 vs BF16: {error:.4f}")
    assert 0 < error < 0.1
