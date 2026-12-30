# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deplot FP8 self-quantization: weight quantizer, recipe, scale table, tool and tiny engines."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.deplot import calibrate_fp8_scales, model as owned, quantization  # noqa: E402

DEPLOT_CONFIG = {
    "model_type": "pix2struct",
    "vision_config": {
        "hidden_size": 768,
        "d_ff": 2048,
        "d_kv": 64,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "patch_embed_hidden_size": 768,
        "seq_len": 4096,
    },
    "text_config": {
        "hidden_size": 768,
        "d_ff": 2048,
        "d_kv": 64,
        "num_heads": 12,
        "num_layers": 12,
        "vocab_size": 50244,
        "tie_word_embeddings": False,
    },
}


def _tiny_config():
    return owned.resolve_config(
        {
            "model_type": "pix2struct",
            "vision_config": {
                "hidden_size": 32,
                "d_ff": 64,
                "d_kv": 8,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "patch_embed_hidden_size": 48,
                "seq_len": 32,
            },
            "text_config": {
                "hidden_size": 32,
                "d_ff": 64,
                "d_kv": 8,
                "num_heads": 4,
                "num_layers": 2,
                "vocab_size": 73,
                "tie_word_embeddings": False,
            },
        }
    )


def _tiny_weights(config, seed=0):
    rng = np.random.default_rng(seed)
    return {
        name: (rng.standard_normal(shape) * 0.2 + (1.0 if "norm" in name else 0.0)).astype(
            np.float32
        )
        for name, shape in owned.required_shapes(config).items()
    }


def _table(config, value=4.0 / 448):
    return {name: value for name in quantization.projections(config)}


def test_weight_quantizer_scale_and_round_trip():
    weight = np.linspace(-3.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (8, 8)
    assert scale == pytest.approx(3.0 / 448, rel=2**-8)
    assert scale == float(np.asarray(scale, dtype=ml_dtypes.bfloat16))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 3.0 / 16  # e4m3 keeps 3 mantissa bits
    assert np.abs(restored).max() == pytest.approx(3.0, rel=2**-7)


def test_weight_quantizer_floor_and_non_finite():
    packed, scale = quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()
    with pytest.raises(ValueError, match="finite"):
        quantization.quantize_fp8_weight(np.array([[np.nan, 1.0]], np.float32))


def test_recipe_covers_every_encoder_and_decoder_projection():
    config = owned.resolve_config(DEPLOT_CONFIG)
    names = quantization.projections(config)
    assert len(names) == len(set(names)) == 12 * 7 + 12 * 11
    shapes = owned.required_shapes(config)
    assert all(name + ".weight" in shapes for name in names)
    assert not any("lm_head" in name or "patch_projection" in name for name in names)
    assert quantization.kind("encoder.encoder.layer.3.mlp.wo") == "encoder.encoder.mlp.wo"
    assert (
        quantization.kind("decoder.layer.11.self_attention.attention.key")
        == "decoder.self_attention.attention.key"
    )


def test_committed_scale_table_matches_the_recipe():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert len(table) == 1
    ((key, scales),) = table.items()
    assert key.startswith("deplot-v768x12-i2048-t768x12-i2048-w")
    names = quantization.projections(owned.resolve_config(DEPLOT_CONFIG))
    assert sorted(scales) == sorted(names)
    values = {name: value for name, value in scales.items() if value is not None}
    assert all(type(v) is float and np.isfinite(v) and v > 0 for v in values.values())
    kinds = {}
    for name, value in values.items():
        kinds.setdefault(quantization.kind(name), []).append(value)
    for name, value in values.items():
        assert value <= quantization.OUTLIER_RATIO * np.median(kinds[quantization.kind(name)])


def test_scale_table_marks_outliers_and_refuses_missing_inputs():
    names = [f"encoder.encoder.layer.{layer}.mlp.wo" for layer in range(4)]
    amax = {name: 448.0 for name in names}
    amax[names[2]] = 448.0 * 21
    table = calibrate_fp8_scales.scale_table(amax, names)
    assert table[names[0]] == 1.0 and table[names[2]] is None
    del amax[names[1]]
    with pytest.raises(RuntimeError, match="no calibration input"):
        calibrate_fp8_scales.scale_table(amax, names)


def test_calibration_hooks_reach_every_projection():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Pix2StructConfig(
        text_config=transformers.Pix2StructTextConfig(
            hidden_size=32,
            d_ff=48,
            d_kv=8,
            num_heads=4,
            num_layers=2,
            vocab_size=73,
            tie_word_embeddings=False,
        ).to_dict(),
        vision_config=transformers.Pix2StructVisionConfig(
            hidden_size=32,
            d_ff=48,
            d_kv=8,
            num_attention_heads=4,
            num_hidden_layers=2,
            patch_embed_hidden_size=48,
            seq_len=32,
        ).to_dict(),
    )
    torch.manual_seed(0)
    model = transformers.Pix2StructForConditionalGeneration(config).eval()
    names = quantization.projections(owned.resolve_config(config.to_dict()))

    def processor(images, text, return_tensors):
        patches = torch.randn(1, 12, 50)
        patches[0, :, :2] = torch.arange(1, 13)[:, None] % 4 + 1
        mask = torch.ones(1, 12)
        return transformers.BatchFeature({"flattened_patches": patches, "attention_mask": mask})

    amax = calibrate_fp8_scales.collect_amax(model, processor, [None, None], names, 3)
    assert sorted(amax) == sorted(names) and all(value > 0 for value in amax.values())
    assert set(calibrate_fp8_scales.scale_table(amax, names)) == set(names)


def test_context_refuses_unknown_stale_or_bad_tables(monkeypatch):
    config = _tiny_config()
    weights = _tiny_weights(config)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.make_quant_context(weights, config)
    table = _table(config)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: table)
    assert len(quantization.make_quant_context(weights, config).input_scales) == 2 * 7 + 2 * 11
    table["decoder.layer.0.mlp.DenseReluDense.wo"] = None
    context = quantization.make_quant_context(weights, config)
    assert not context.should_quantize("decoder.layer.0.mlp.DenseReluDense.wo")
    for bad in (0.0, -0.1, float("inf"), float("nan"), "0.1", True):
        table["decoder.layer.0.mlp.DenseReluDense.wo"] = bad
        with pytest.raises(ValueError, match="scale"):
            quantization.make_quant_context(weights, config)
    del table["decoder.layer.0.mlp.DenseReluDense.wo"]
    with pytest.raises(ValueError, match="without an entry"):
        quantization.make_quant_context(weights, config)
    table["decoder.layer.0.mlp.DenseReluDense.wo"] = 0.01
    table["decoder.layer.7.mlp.DenseReluDense.wo"] = 0.01
    with pytest.raises(ValueError, match="without a projection"):
        quantization.make_quant_context(weights, config)
    del table["decoder.layer.7.mlp.DenseReluDense.wo"]
    weights["decoder.layer.0.mlp.DenseReluDense.wo.input_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantization.make_quant_context(weights, config)


def test_build_refuses_fp8_with_fp32_and_other_formats(tmp_path):
    base = dict(
        dynamic_kv_cache=False,
        max_prefill_tokens=None,
        task="images_text_to_text",
        backend="trt",
        model_dir=tmp_path,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        fp32_layers=(),
    )
    with pytest.raises(ValueError, match="needs precision bf16"):
        owned.build(SimpleNamespace(**base, precision="fp32", quantization="fp8"), None)
    with pytest.raises(NotImplementedError, match="none or fp8"):
        owned.build(SimpleNamespace(**base, precision="bf16", quantization="int8"), None)


def test_builder_options_keep_detailed_names_and_turn_off_dual_gemm():
    options = SimpleNamespace(
        profiling_verbosity=None, all_build_routes="peep:match_dual_gemm,peep:other"
    )
    quantization.configure_fp8_build(options)
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert options.build_route == "-peep:match_dual_gemm=off"
    options = SimpleNamespace(profiling_verbosity=None, all_build_routes="")
    quantization.configure_fp8_build(options)
    assert not hasattr(options, "build_route")


def _run(engine_bytes, inputs):
    torch = pytest.importorskip("torch")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    context = engine.create_execution_context()
    tensors = {name: value.cuda() for name, value in inputs.items()}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            tensors[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    return {name: tensor.cpu() for name, tensor in tensors.items()}, info


def test_tiny_fp8_engine_follows_the_bf16_engine(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    config = _tiny_config()
    weights = _tiny_weights(config)
    # Room for the largest activations of the random tiny model, so FP8 does not clip.
    table = _table(config, 32.0 / 448)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: table)
    quant = quantization.make_quant_context(weights, config)
    rng = np.random.default_rng(3)
    patches = np.zeros((12, 50), np.float32)
    patches[:9, :2] = [(row + 1, col + 1) for row in range(3) for col in range(3)]
    patches[:9, 2:] = rng.normal(0, 0.5, (9, 48))
    mask = torch.tensor([1.0] * 9 + [0.0] * 3)
    outputs = {}
    for name, ctx in (("plain", None), ("fp8", quant)):
        encoder = owned.compile_engine(
            config, weights, 12, 8, "encoder", precision="bf16", quant=ctx
        )
        decoder = owned.compile_engine(
            config, weights, 12, 8, "decoder", precision="bf16", quant=ctx
        )
        encoded, encoder_info = _run(
            encoder, {"flattened_patches": torch.from_numpy(patches), "source_mask": mask}
        )
        state = {key: value for key, value in encoded.items() if key.startswith("cross_")}
        for layer in range(2):
            for part in "kv":
                state[f"past_{part}_{layer}"] = torch.zeros(8, 32)
        decoded, decoder_info = _run(
            decoder,
            {
                **state,
                "input_ids": torch.tensor([5], dtype=torch.int32),
                "position": torch.tensor([0], dtype=torch.int32),
                "source_mask": mask,
            },
        )
        outputs[name] = (encoded, decoded, encoder_info + decoder_info)
    for index in (0, 1):
        for key, expected in outputs["plain"][index].items():
            actual = outputs["fp8"][index][key]
            assert torch.isfinite(actual).all(), key
            if not expected.is_floating_point():
                continue  # integer engine inputs
            if expected.abs().max() > 0 and key not in ("source_mask",):
                cosine = torch.nn.functional.cosine_similarity(
                    actual.flatten(), expected.flatten(), dim=0
                )
                # Random tiny weights do not average FP8 rounding out as wide layers do.
                assert cosine > 0.95, (key, float(cosine))
    assert "FP8" in outputs["fp8"][2].upper() and "FP8" not in outputs["plain"][2].upper()


def test_context_starts_one_quantize_cache_per_network():
    # The encoder and decoder networks share one context; a cached tensor of a freed network
    # must never feed the next one.
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    quant = quantization.DeplotQuantContext({"a": 0.01, "b": 0.01})
    weight = np.ones((4, 8), np.float32)
    for _ in range(3):
        network = builder.create_network(flags)
        x = network.add_input("x", trt.bfloat16, (2, 8))
        for name in ("a", "b"):
            network.mark_output(quant.matmul(network, x, name, weight))
        layers = [network.get_layer(index).type for index in range(network.num_layers)]
        assert layers.count(trt.LayerType.QUANTIZE) == 1
        assert quant._network is network
        del network, x
