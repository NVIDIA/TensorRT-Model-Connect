# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LLaVA-NeXT decoder: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.llava_next import calibrate_scales, quantization
from families.llava_next.config import ModelConfig
from families.llava_next.model import build
from families.llava_next.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
)
from tensorrt_model_connect import BuildRequest

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "llava_next-h4096-l32-i14336"
STEMS = tuple(stem for _, stem in PROJECTIONS)
# The down projection of layer 1 sees the massive activations (25x the median of its kind).
OUTLIERS = ["layer.1.w_down"]


def _config(**changes):
    values = {
        "hidden": 4096,
        "intermediate": 14336,
        "layers": 32,
        "heads": 32,
        "kv_heads": 8,
        "dim": 128,
        "vocab": 32064,
        "max_position": 32768,
        "rms_eps": 1e-5,
        "rope_theta": 1e6,
        "eos": 2,
        "image_id": 32000,
        "vision_eps": 1e-5,
    }
    values.update(changes)
    return ModelConfig(**values)


MISTRAL_7B = _config()


def _norm(head=None):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(4096, np.float16)
    norm[:8] = SCALES[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max())


def test_fp8_weight_scale_has_a_floor_for_zero_and_tiny_weights():
    import ml_dtypes

    for weight in (np.zeros((4, 16), np.float32), np.full((4, 16), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR > 0
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()
        np.testing.assert_allclose(restored, weight, atol=WEIGHT_SCALE_FLOOR)


def test_fp8_weight_with_a_nonfinite_value_is_rejected():
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_scale_file_covers_every_projection_of_the_published_model():
    assert list(SCALES) == [KEY] == [scale_key(MISTRAL_7B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(32) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    assert [name for name, value in entry.items() if value is None] == OUTLIERS


def test_outlier_rule_drops_only_scales_above_20x_the_median_of_their_kind():
    scales = {f"layer.{layer}.{stem}": 1.0 for layer in range(4) for stem in STEMS}
    scales["layer.3.w_down"] = 21.0
    scales["layer.2.w_o"] = 19.0
    kept = calibrate_scales.drop_outliers(scales)
    assert kept["layer.3.w_down"] is None
    assert kept["layer.2.w_o"] == 19.0
    assert sum(value is None for value in kept.values()) == 1


def test_calibration_names_match_both_module_layouts_and_skip_other_modules():
    for name in (
        "language_model.model.layers.3.mlp.down_proj",
        "model.language_model.layers.3.mlp.down_proj",
    ):
        assert calibrate_scales.projection_name(name) == "layer.3.w_down"
    assert (
        calibrate_scales.projection_name("model.language_model.layers.12.self_attn.o_proj")
        == "layer.12.w_o"
    )
    for name in (
        "model.vision_tower.vision_model.encoder.layers.3.mlp.fc1",
        "model.vision_tower.vision_model.encoder.layers.3.self_attn.q_proj",
        "model.multi_modal_projector.linear_1",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert calibrate_scales.projection_name(name) is None


def test_fp8_recipe_quantizes_every_projection_except_the_outliers():
    recipe = decoder_quantization(MISTRAL_7B, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(expected) == 7 * 32 - len(OUTLIERS)
    assert not set(OUTLIERS) & set(recipe.input_scales)
    for stem in STEMS:
        kind = [value for name, value in recipe.input_scales.items() if name.endswith("." + stem)]
        assert max(kind) < 20 * statistics.median(kind)


def test_missing_or_invalid_scale_entries_are_rejected(monkeypatch):
    for broken, error in (
        (lambda entry: entry.pop("layer.3.w_up"), "no entry"),
        (lambda entry: entry.update({"layer.3.w_up": 0.0}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": float("nan")}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": True}), "positive"),
        (lambda entry: entry.update({"layer.3.w_up": "0.1"}), "positive"),
    ):
        entry = dict(SCALES[KEY]["scales"])
        broken(entry)
        monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(MISTRAL_7B, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = _config(layers=40, hidden=5120, intermediate=14336)
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(), "fp8")
    # Same decoder config, other weights (for example a fine-tune).
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(MISTRAL_7B, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(MISTRAL_7B, _norm(), unsupported)


@pytest.mark.parametrize(
    "routes, route",
    [("peep:match_dual_gemm,peep:other", "-peep:match_dual_gemm=off"), ("peep:other", "")],
)
def test_fused_gate_up_kernel_is_turned_off_when_the_knob_is_listed(routes, route):
    trt = pytest.importorskip("tensorrt")

    class Options:
        all_build_routes = routes
        build_route = ""
        profiling_verbosity = None

    options = Options()
    QuantContext({}).configure(options)
    assert options.build_route == route
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.parametrize(
    "change, error",
    [
        ({"quantization": "int8"}, "quantization"),
        ({"quantization": "nvfp4"}, "quantization"),
        ({"quantization": "fp8", "precision": "bf16"}, "FP16"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    request = BuildRequest(
        **{
            "model_dir": tmp_path,
            "output_path": tmp_path / "x.bundle",
            "family": "llava_next",
            "task": "images_text_to_text",
            "precision": "fp16",
            **change,
        }
    )
    with pytest.raises(ValueError, match=error):
        build(request, object())


def test_already_quantized_checkpoint_tensors_are_listed(tmp_path):
    from safetensors.numpy import save_file

    from families.llava_next.model import Checkpoint

    save_file(
        {
            "language_model.model.layers.0.mlp.up_proj.weight": np.ones((2, 2), np.float16),
            "language_model.model.layers.0.mlp.up_proj.weight_scale": np.ones(1, np.float32),
            "language_model.model.layers.0.mlp.up_proj.input_scale": np.ones(1, np.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    assert Checkpoint(tmp_path).quantized_names() == [
        "language_model.model.layers.0.mlp.up_proj.input_scale",
        "language_model.model.layers.0.mlp.up_proj.weight_scale",
    ]


class _TinyCheckpoint:
    """The tensors ``build_decoder`` reads, random FP16, with the real names."""

    def __init__(self, cfg):
        rng = np.random.default_rng(0)
        kv = cfg.kv_heads * cfg.dim

        def matrix(rows, columns):
            return (rng.standard_normal((rows, columns)) / np.sqrt(columns)).astype(np.float16)

        prefix = "language_model.model"
        self.values = {
            f"{prefix}.embed_tokens.weight": matrix(cfg.vocab, cfg.hidden) * 8,
            f"{prefix}.norm.weight": np.ones(cfg.hidden, np.float16),
            "language_model.lm_head.weight": matrix(cfg.vocab, cfg.hidden),
        }
        for layer in range(cfg.layers):
            name = f"{prefix}.layers.{layer}"
            for norm in ("input_layernorm", "post_attention_layernorm"):
                self.values[f"{name}.{norm}.weight"] = np.ones(cfg.hidden, np.float16)
            for key, rows, columns in (
                ("self_attn.q_proj", cfg.hidden, cfg.hidden),
                ("self_attn.k_proj", kv, cfg.hidden),
                ("self_attn.v_proj", kv, cfg.hidden),
                ("self_attn.o_proj", cfg.hidden, cfg.hidden),
                ("mlp.gate_proj", cfg.intermediate, cfg.hidden),
                ("mlp.up_proj", cfg.intermediate, cfg.hidden),
                ("mlp.down_proj", cfg.hidden, cfg.intermediate),
            ):
                self.values[f"{name}.{key}.weight"] = matrix(rows, columns)
        self.weights = []

    def tensor(self, name, shape, *, keep=True):
        value = self.values[name]
        assert value.shape == shape
        if keep:
            self.weights.append(value)
        return value


@pytest.mark.gpu
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.llava_next.decoder import build_decoder

    cfg = _config(
        hidden=128, intermediate=256, layers=2, heads=4, kv_heads=2, dim=32, vocab=128, image_id=127
    )
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: scales)
    recipe = decoder_quantization(cfg, np.ones(128, np.float16), "fp8")
    assert len(recipe.input_scales) == 13
    length, rows, kv = 16, 3, cfg.kv_heads * cfg.dim
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    mask = torch.full((rows, 1 + rows), float("-inf"), device="cuda")
    mask[:, 1:] = torch.triu(torch.full((rows, rows), float("-inf"), device="cuda"), 1)
    inputs = {
        "ids": torch.tensor([5, 17, 42], dtype=torch.int32, device="cuda"),
        "positions": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "attention_mask": mask,
        "image_rows": torch.zeros(rows, cfg.hidden, device="cuda"),
        "image_mask": torch.zeros(rows, 1, dtype=torch.int32, device="cuda"),
    }
    for layer in range(2):
        for kind in ("k", "v"):
            inputs[f"cache_{kind}_{layer}"] = torch.zeros(1, kv, dtype=torch.float16, device="cuda")
    logits = {}
    for name, quant in (("fp16", None), ("fp8", recipe)):
        checkpoint = _TinyCheckpoint(cfg)
        plan = build_decoder(checkpoint, cfg, length, False, quant)
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if key == "logits" else torch.float16
                outputs[key] = torch.empty(
                    tuple(context.get_tensor_shape(key)), dtype=dtype, device="cuda"
                )
                context.set_tensor_address(key, outputs[key].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        info = (
            engine.create_engine_inspector()
            .get_engine_information(trt.LayerInformationFormat.JSON)
            .lower()
        )
        assert ("fp8" in info or "e4m3" in info) == (name == "fp8"), name
        logits[name] = outputs["logits"].reshape(-1)
        # FP8 projections read their FP16 weights once and keep only the FP8 bytes.
        expected = 2 * 7 if quant is None else 1
        assert sum(value.ndim == 2 for value in checkpoint.weights) == expected + 2
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["fp16"], dim=0)
    assert cosine > 0.98, float(cosine)
