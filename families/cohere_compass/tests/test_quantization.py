# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cohere Compass FP8 self-quantization: weight quantizer, recipe, scale table, tool and engines."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.cohere_compass import calibrate_fp8_scales, model as owned, quantization  # noqa: E402
from families.cohere_compass.checkpoint import (  # noqa: E402
    BF16,
    _text_shapes,
    _vision_shapes,
)
from families.cohere_compass.config import parse_config  # noqa: E402
from families.cohere_compass.decoder import define_decoder  # noqa: E402

STEMS = quantization.TEXT_PROJECTIONS


def _tiny_raw(layers=2):
    return {
        "model_type": "cohere_compass",
        "architectures": ["CohereCompassForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "cohere_compass_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": layers,
            "vocab_size": 256,
            "head_dim": 16,
            "layer_types": ["sliding_attention"] * (layers - 1) + ["full_attention"],
            "rope_parameters": {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 50000,
                    "mrope_interleaved": True,
                    "mrope_section": [4, 2, 2],
                },
                "full_attention": None,
            },
            "sliding_window": 4096,
            "max_position_embeddings": 500000,
            "hidden_act": "silu",
            "layer_norm_eps": 1e-5,
            "logit_scale": 0.25,
            "attention_bias": False,
            "tie_word_embeddings": True,
            "bos_token_id": 2,
            "eos_token_id": 3,
        },
        "vision_config": {
            "model_type": "cohere_compass_vision",
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 48,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
            "depth": 2,
            "deepstack_visual_indexes": [0],
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        "fusion_config": {"patch_embeddings": True},
        "vision_start_token_id": 4,
        "vision_end_token_id": 5,
        "image_token_id": 6,
        "video_token_id": 7,
    }


def _tiny(layers=2, seed=0):
    cfg = parse_config(_tiny_raw(layers))
    rng = np.random.default_rng(seed)
    shapes = _text_shapes(cfg.text) | _vision_shapes(cfg.vision, cfg.text.width)
    tensors = {
        name: (rng.standard_normal(shape) * 0.2 + (1.0 if "norm" in name else 0.0)).astype(BF16)
        for name, shape in shapes.items()
    }
    return cfg, tensors.__getitem__


def _table(cfg, value=4.0 / 448):
    return {name: value for name in quantization.projections(cfg)}


def test_weight_quantizer_scale_and_round_trip():
    weight = np.linspace(-3.0, 3.0, 64, dtype=np.float32).reshape(8, 8).astype(BF16)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (8, 8)
    assert scale == float(np.asarray(3.0 / 448, dtype=BF16))
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight.astype(np.float32), rtol=0.07, atol=1e-6)
    _, floor = quantization.quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert floor == float(np.asarray(2.0**-24, dtype=BF16))
    with pytest.raises(ValueError, match="finite"):
        quantization.quantize_fp8_weight(np.array([[np.nan]], np.float32))


def test_recipe_covers_every_decoder_projection():
    cfg, _ = _tiny(layers=3)
    names = quantization.projections(cfg)
    assert len(names) == 3 * len(STEMS) == len(set(names))
    assert names[0] == "model.language_model.layers.0.self_attn.q_proj"
    assert {quantization.kind(name) for name in names} == {
        f"model.language_model.{stem}" for stem in STEMS
    }
    assert not any("visual" in name or "embed" in name for name in names)


def test_committed_scale_table_matches_the_recipe():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert len(table) == 1
    ((key, scales),) = table.items()
    assert key.startswith("cohere_compass-t2048x28-i6144-h16x8x128-w")
    expected = {
        f"model.language_model.layers.{layer}.{stem}" for layer in range(28) for stem in STEMS
    }
    assert set(scales) == expected
    values = [value for value in scales.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    assert len(scales) - len(values) <= 3


def test_scale_table_marks_outliers_and_refuses_missing_inputs():
    cfg, _ = _tiny(layers=3)
    names = quantization.projections(cfg)
    amax = {name: 4.0 for name in names}
    amax["model.language_model.layers.1.mlp.down_proj"] = 400.0
    table = calibrate_fp8_scales.scale_table(amax, names)
    assert table["model.language_model.layers.1.mlp.down_proj"] is None
    assert table["model.language_model.layers.0.mlp.down_proj"] == pytest.approx(4.0 / 448)
    del amax[names[0]]
    with pytest.raises(RuntimeError, match="saw no calibration input"):
        calibrate_fp8_scales.scale_table(amax, names)


def test_calibration_hooks_reach_every_projection():
    torch = pytest.importorskip("torch")
    cfg, _ = _tiny(layers=2)
    names = quantization.projections(cfg)

    class Model(torch.nn.Module):
        device = "cpu"

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleDict(
                {name.replace(".", "_"): torch.nn.Linear(4, 4) for name in names}
            )

        def named_modules(self, *args, **kwargs):
            yield from ((name, self.layers[name.replace(".", "_")]) for name in names)

        def generate(self, **values):
            for index, layer in enumerate(self.layers.values()):
                layer(torch.full((1, 4), float(index + 1)))

    processor = SimpleNamespace(
        apply_chat_template=lambda *_, **__: SimpleNamespace(to=lambda device: {})
    )
    amax = calibrate_fp8_scales.collect_amax(Model(), processor, [(None, "prompt")], names)
    assert amax == {name: float(index + 1) for index, name in enumerate(names)}


def test_context_refuses_unknown_stale_or_bad_tables(monkeypatch):
    cfg, weights = _tiny()
    table = _table(cfg)

    def use(value):
        monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: value)

    use(table)
    assert len(quantization.make_quant_context(weights, cfg).input_scales) == len(table)
    use({name: value for name, value in table.items() if "down_proj" not in name})
    with pytest.raises(ValueError, match="without an entry"):
        quantization.make_quant_context(weights, cfg)
    use({**table, "model.language_model.layers.9.mlp.up_proj": 0.1})
    with pytest.raises(ValueError, match="without a projection"):
        quantization.make_quant_context(weights, cfg)
    use({**table, quantization.projections(cfg)[0]: -1.0})
    with pytest.raises(ValueError, match="finite positive"):
        quantization.make_quant_context(weights, cfg)
    use(dict.fromkeys(table))
    with pytest.raises(RuntimeError, match="matched no projection"):
        quantization.make_quant_context(weights, cfg)
    monkeypatch.undo()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.make_quant_context(weights, cfg)


def test_build_refuses_other_quantization_formats():
    request = SimpleNamespace(
        dynamic_kv_cache=False,
        family="cohere_compass",
        task="images_text_to_text",
        backend="trt",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="none or fp8"):
        owned.build(request, None)


def test_builder_options_keep_detailed_names_and_turn_off_dual_gemm():
    options = SimpleNamespace(all_build_routes="peep:match_dual_gemm,other")
    quantization.configure_fp8_build(options)
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert options.build_route == "-peep:match_dual_gemm=off"
    options = SimpleNamespace(all_build_routes="")
    quantization.configure_fp8_build(options)
    assert not hasattr(options, "build_route")


def _network():
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    return builder, builder.create_network(flags)


def _layer_types(network):
    return [network.get_layer(index).type for index in range(network.num_layers)]


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_that_read_one_tensor_share_one_quantize():
    cfg, weights = _tiny(layers=2)
    quant = quantization.CompassQuantContext(_table(cfg))
    builder, network = _network()
    define_decoder(network, builder.create_optimization_profile(), cfg.text, weights, 16, 1, quant)
    types = _layer_types(network)
    # The parallel block feeds q, k, v, gate and up from one norm; o and down have their own.
    assert types.count(trt.LayerType.QUANTIZE) == 3 * 2
    assert types.count(trt.LayerType.DEQUANTIZE) == 3 * 2 + len(STEMS) * 2


@pytest.mark.gpu
@pytest.mark.trt
def test_context_starts_one_quantize_cache_per_network():
    # The vision and decoder networks share one context; a cached tensor of a freed network
    # must never feed the next one.
    quant = quantization.CompassQuantContext({"a": 0.01, "b": 0.01})
    weight = np.ones((4, 8), BF16)
    for _ in range(3):
        _, network = _network()
        x = network.add_input("x", trt.bfloat16, (2, 8))
        for name in ("a", "b"):
            network.mark_output(quant.matmul(network, x, name, weight))
        assert _layer_types(network).count(trt.LayerType.QUANTIZE) == 1
        assert quant._network is network
        del network, x


def _decoder_engine(cfg, weights, quant, rows):
    builder, network = _network()
    profile = builder.create_optimization_profile()
    define_decoder(network, profile, cfg.text, weights, rows, 1, quant)
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quantization.configure_fp8_build(options)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    return trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_decoder_follows_the_bf16_decoder():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    cfg, weights = _tiny(layers=2)
    # Room for the largest activations of the random tiny model, so FP8 does not clip.
    quant = quantization.CompassQuantContext(_table(cfg, 32.0 / 448))
    rows = 6
    width, dim = cfg.text.width, cfg.text.head_dim
    angles = torch.arange(rows, dtype=torch.float32)[:, None] * torch.rand(1, dim)
    causal = torch.full((rows, rows), float("-inf")).triu(1)[None]
    feeds = {
        "token_ids": torch.tensor([2, 8, 9, 10, 11, 12], dtype=torch.int32),
        "last_token": torch.tensor([rows - 1], dtype=torch.int32),
        "image_mask": torch.zeros(rows, 1, dtype=torch.int32),
        "image_features": torch.zeros(rows, width),
        "deepstack_0": torch.zeros(rows, width),
        "text_cos": angles.cos(),
        "text_sin": angles.sin(),
        "sliding_mask": causal,
        "causal_mask": causal,
    }
    logits, infos = [], []
    for context in (None, quant):
        engine = _decoder_engine(cfg, weights, context, 8)
        execution = engine.create_execution_context()
        tensors = {name: value.cuda().contiguous() for name, value in feeds.items()}
        for name, tensor in tensors.items():
            assert execution.set_input_shape(name, tuple(tensor.shape))
            assert execution.set_tensor_address(name, tensor.data_ptr())
        out = torch.empty(1, cfg.text.vocab_size, device="cuda")
        assert execution.set_tensor_address("logits", out.data_ptr())
        assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        logits.append(out.cpu())
        inspector = engine.create_engine_inspector()
        infos.append(inspector.get_engine_information(trt.LayerInformationFormat.JSON).upper())
    assert torch.isfinite(logits[1]).all()
    cosine = torch.nn.functional.cosine_similarity(logits[0].flatten(), logits[1].flatten(), dim=0)
    # Random tiny weights do not average FP8 rounding out as wide layers do.
    assert cosine > 0.95, float(cosine)
    assert "FP8" in infos[1] and "FP8" not in infos[0]
