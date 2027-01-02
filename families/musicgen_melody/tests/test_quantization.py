# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight-only quantization of the MusicGen Melody decoder MLP."""

import ml_dtypes
import numpy as np
import pytest

from families.musicgen_melody import model
from families.musicgen_melody.quantization import (
    FP8_E4M3_MAX,
    PROJECTIONS,
    QUANTIZATIONS,
    fp8_weight_linear,
    quantize_fp8_weight,
)


def _decode(packed, scale):
    return packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float32(scale)


def test_quantize_fp8_weight_scale_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((64, 48)).astype(np.float32) * 0.05
    weight[3, 7] = 0.9
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert packed.flags.c_contiguous
    # The scale is amax / 448 rounded to BF16 (the Dequantize type).
    assert scale == pytest.approx(0.9 / FP8_E4M3_MAX, rel=2**-8)
    assert scale == float(np.float32(scale).astype(ml_dtypes.bfloat16))
    restored = _decode(packed, scale)
    # e4m3 keeps 3 mantissa bits: relative rounding error at most 2**-4 for normal values.
    normal = np.abs(weight) >= scale * 2.0**-6
    assert np.all(np.abs(restored - weight)[normal] <= np.abs(weight)[normal] * 2.0**-4 + 1e-12)
    # Subnormal values round to a grid of scale * 2**-9.
    assert np.all(np.abs(restored - weight)[~normal] <= scale * 2.0**-10 + 1e-12)
    assert np.isfinite(restored).all()


@pytest.mark.parametrize("value", [0.0, np.inf, np.nan])
def test_quantize_fp8_weight_rejects_unusable_weights(value):
    weight = np.full((4, 4), value, dtype=np.float32)
    with pytest.raises(ValueError, match="FP8 weight"):
        quantize_fp8_weight(weight)


def test_quantization_options():
    assert QUANTIZATIONS == ("fp8",)
    assert PROJECTIONS == ("fc1", "fc2")
    common = dict(
        backend="trt",
        context_parallel_size=1,
        dynamic_kv_cache=False,
        fp32_layers=None,
        image_height=None,
        image_width=None,
        max_batch_size=1,
        max_sequence_length=54,
        mtp_seq_len=None,
        task="text_to_audio",
        tensor_parallel_size=1,
        video_num_frames=None,
    )
    assert model.validate_request(precision="fp16", quantization="fp8", **common) == 54
    assert model.validate_request(precision="fp16", quantization="none", **common) == 54
    for precision, quantization in (("fp32", "fp8"), ("fp16", "nvfp4"), ("fp16", "int8")):
        with pytest.raises(ValueError, match="quantization=fp8 with precision=fp16"):
            model.validate_request(precision=precision, quantization=quantization, **common)
    with pytest.raises(ValueError, match="quantization=fp8 with precision=fp16"):
        model.build_decoder({}, {}, 11, False, precision="fp32", quantization="fp8")


def _tiny_decoder_state(layers, hidden, ffn):
    rng = np.random.default_rng(0)
    root = "decoder.model.decoder"
    state = {
        "audio_enc_to_dec_proj.weight": rng.standard_normal((hidden, 12)).astype(np.float32),
        "audio_enc_to_dec_proj.bias": rng.standard_normal((hidden,)).astype(np.float32),
    }
    for i in range(4):
        state[f"{root}.embed_tokens.{i}.weight"] = rng.standard_normal((2049, hidden)).astype(
            np.float32
        )
        state[f"decoder.lm_heads.{i}.weight"] = rng.standard_normal((2048, hidden)).astype(
            np.float32
        )
    norms = ("layer_norm",) + tuple(
        f"layers.{i}.{norm}"
        for i in range(layers)
        for norm in ("self_attn_layer_norm", "final_layer_norm")
    )
    for name in norms:
        state[f"{root}.{name}.weight"] = np.ones(hidden, dtype=np.float32)
        state[f"{root}.{name}.bias"] = np.zeros(hidden, dtype=np.float32)
    for i in range(layers):
        for key in ("q", "k", "v", "out"):
            state[f"{root}.layers.{i}.self_attn.{key}_proj.weight"] = rng.standard_normal(
                (hidden, hidden)
            ).astype(np.float32)
        state[f"{root}.layers.{i}.fc1.weight"] = rng.standard_normal((ffn, hidden)).astype(
            np.float32
        )
        state[f"{root}.layers.{i}.fc2.weight"] = rng.standard_normal((hidden, ffn)).astype(
            np.float32
        )
    return state


def test_fp8_decoder_stores_every_mlp_weight_as_fp8(monkeypatch):
    trt = pytest.importorskip("tensorrt")
    from families.musicgen_melody.graph import Graph

    layers, hidden, ffn = 48, 8, 16
    config = {
        "chroma_length": 4,
        "decoder": {
            "hidden_size": hidden,
            "num_attention_heads": 2,
            "num_codebooks": 4,
            "num_hidden_layers": layers,
            "max_position_embeddings": 256,
        },
    }
    state = _tiny_decoder_state(layers, hidden, ffn)
    seen = {}

    def finish(self, output, name):
        net = self.net
        kinds = [net.get_layer(i) for i in range(net.num_layers)]
        seen["detailed"] = self.detailed
        seen["fp8_constants"] = sum(
            1
            for layer in kinds
            if layer.type == trt.LayerType.CONSTANT and layer.get_output(0).dtype == trt.fp8
        )
        seen["dequantize"] = [
            layer.get_output(0).dtype for layer in kinds if layer.type == trt.LayerType.DEQUANTIZE
        ]
        seen["quantize"] = sum(1 for layer in kinds if layer.type == trt.LayerType.QUANTIZE)
        seen["mm_types"] = [
            layer.get_input(0).dtype
            for layer in kinds
            if layer.type == trt.LayerType.MATRIX_MULTIPLY
        ]
        return b""

    monkeypatch.setattr(Graph, "finish", finish)
    model.build_decoder(state, config, 11, False, precision="fp16", quantization="fp8")
    kept = len(model.TF32_LAYERS)
    assert seen["detailed"] is True
    # fc1 and fc2 of every layer, edge layers included; activations are not quantized.
    assert seen["fp8_constants"] == 2 * layers
    assert seen["dequantize"] == [trt.bfloat16] * (2 * layers)
    assert seen["quantize"] == 0
    mm = seen["mm_types"]
    assert mm.count(trt.bfloat16) == 2 * layers
    assert mm.count(trt.float16) == (layers - kept) * 4
    assert mm.count(trt.float32) == kept * 4 + layers * 2 + 4

    model.build_decoder(state, config, 11, False, precision="fp16")
    assert seen["detailed"] is False
    assert seen["fp8_constants"] == 0 and seen["dequantize"] == []


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_weight_linear_engine_matches_dequantized_weight():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from families.musicgen_melody.graph import Graph

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    x = rng.standard_normal((1, 16, 32)).astype(np.float32)
    g = Graph(verbose=False, optimization_level=3, detailed=True)
    inp = g.net.add_input("x", trt.float32, x.shape)
    out = g.cast(fp8_weight_linear(g, inp, weight), trt.float32)
    plan = g.finish(out, "y")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x_dev = torch.from_numpy(x).cuda()
    y_dev = torch.empty((1, 16, 64), dtype=torch.float32, device="cuda")
    context.set_tensor_address("x", x_dev.data_ptr())
    context.set_tensor_address("y", y_dev.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = y_dev.cpu().numpy()

    packed, scale = quantize_fp8_weight(weight.T)
    x_bf16 = x.astype(ml_dtypes.bfloat16).astype(np.float32)
    expected = x_bf16 @ _decode(packed, scale)
    exact = x @ weight.T
    assert np.isfinite(actual).all()
    # The engine applies the FP8 weight (BF16 output rounding only) ...
    assert np.abs(actual - expected).max() <= 0.01 * np.abs(expected).max()
    # ... and stays close to the unquantized product.
    assert np.abs(actual - exact).max() <= 0.06 * np.abs(exact).max()
