# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Qianfan-OCR language model: recipe, scales, rejected inputs, tiny engines."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.qianfan_ocr import calibrate_scales, quantization
from families.qianfan_ocr.checkpoint import TextConfig
from families.qianfan_ocr.model import build
from families.qianfan_ocr.quantization import (
    ACTIVATION_SCALES_FILENAME,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    QuantContext,
    decoder_quantization,
    final_norm_head,
    quantize_fp8_weight,
    scale_key,
)

SCALES = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
KEY = "qianfan_ocr-h2560-l36-i9728"
STEMS = tuple(stem for _, stem in PROJECTIONS)
# Down projections whose input is more than 20 times the median of their kind.
OUTLIERS = ["layer.16.w_down", "layer.34.w_down", "layer.6.w_down"]


def _text(**changes):
    values = {
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 36,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
    }
    values.update(changes)
    return TextConfig(**values)


QWEN3_4B = _text()


def _norm(head=None, size=2560):
    """A final norm weight; by default with the calibrated checkpoint's first values."""
    norm = np.ones(size, np.float32)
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
    assert list(SCALES) == [KEY] == [scale_key(QWEN3_4B)]
    head = SCALES[KEY]["final_norm_head"]
    assert len(head) == 8 and all(float(np.float32(value)) == value for value in head)
    entry = SCALES[KEY]["scales"]
    assert set(entry) == {f"layer.{layer}.{stem}" for layer in range(36) for stem in STEMS}
    values = [value for value in entry.values() if value is not None]
    assert all(np.isfinite(value) and value > 0 for value in values)
    assert sorted(name for name, value in entry.items() if value is None) == OUTLIERS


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
        "model.vision_model.encoder.layers.3.mlp.fc1",
        "model.vision_model.encoder.layers.3.attn.qkv",
        "model.mlp1.1",
        "model.language_model.layers.3.mlp.down_proj.input_quantizer",
        "lm_head",
    ):
        assert calibrate_scales.projection_name(name) is None


def test_fp8_recipe_quantizes_every_projection_except_the_outliers():
    recipe = decoder_quantization(QWEN3_4B, _norm(), "fp8")
    expected = {name: value for name, value in SCALES[KEY]["scales"].items() if value is not None}
    assert recipe.input_scales == expected
    assert len(expected) == 7 * 36 - len(OUTLIERS)
    assert not set(OUTLIERS) & set(recipe.input_scales)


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
        monkeypatch.setattr(quantization, "load_activation_scales", lambda text, norm: entry)
        with pytest.raises(ValueError, match=error):
            decoder_quantization(QWEN3_4B, _norm(), "fp8")


def test_other_configs_and_other_checkpoints_are_rejected():
    other = _text(num_hidden_layers=28, hidden_size=2048, intermediate_size=6144)
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(other, _norm(size=2048), "fp8")
    # Same language-model config, other weights (for example a fine-tune).
    head = list(SCALES[KEY]["final_norm_head"])
    head[3] += 1e-2
    assert final_norm_head(_norm(head)) != SCALES[KEY]["final_norm_head"]
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(QWEN3_4B, _norm(head), "fp8")
    for unsupported in ("nvfp4", "int8"):
        with pytest.raises(ValueError, match="quantization"):
            decoder_quantization(QWEN3_4B, _norm(), unsupported)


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
        ({"quantization": "int8"}, "quantization must be none or fp8"),
        ({"quantization": "nvfp4"}, "quantization must be none or fp8"),
        ({"quantization": "fp8", "precision": "fp32"}, "requires precision bf16"),
    ],
)
def test_build_rejects_unsupported_quantization_requests(tmp_path, change, error):
    values = dict(
        task="images_text_to_text",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=None,
        fp32_layers=[],
        dynamic_kv_cache=False,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        model_dir=tmp_path,
        max_sequence_length=4096,
        verbose=False,
    )
    values.update(change)
    with pytest.raises(ValueError, match=error):
        build(SimpleNamespace(**values), object())


class _TinyCheckpoint:
    """The tensors the decoder engines read, random BF16 values as float32, with the real names."""

    def __init__(self, text):
        import torch

        rng = np.random.default_rng(0)

        def bf16(values):
            return torch.from_numpy(values.astype(np.float32)).bfloat16().float().numpy()

        def matrix(rows, columns):
            return bf16(rng.standard_normal((rows, columns)) / np.sqrt(columns))

        hidden, kv = text.hidden_size, text.num_key_value_heads * text.head_dim
        prefix = "language_model.model"
        self.values = {
            f"{prefix}.norm.weight": np.ones(hidden, np.float32),
            "language_model.lm_head.weight": matrix(text.vocab_size, hidden),
        }
        for layer in range(text.num_hidden_layers):
            name = f"{prefix}.layers.{layer}"
            for norm in ("input_layernorm", "post_attention_layernorm"):
                self.values[f"{name}.{norm}.weight"] = np.ones(hidden, np.float32)
            for norm in ("q_norm", "k_norm"):
                self.values[f"{name}.self_attn.{norm}.weight"] = np.ones(text.head_dim, np.float32)
            for key, rows, columns in (
                ("self_attn.q_proj", text.num_attention_heads * text.head_dim, hidden),
                ("self_attn.k_proj", kv, hidden),
                ("self_attn.v_proj", kv, hidden),
                ("self_attn.o_proj", hidden, text.num_attention_heads * text.head_dim),
                ("mlp.gate_proj", text.intermediate_size, hidden),
                ("mlp.up_proj", text.intermediate_size, hidden),
                ("mlp.down_proj", hidden, text.intermediate_size),
            ):
                self.values[f"{name}.{key}.weight"] = matrix(rows, columns)

    def get(self, key):
        return self.values[key]


@pytest.mark.gpu
def test_tiny_fp8_decoder_has_fp8_weights_and_tracks_bf16(monkeypatch):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.qianfan_ocr.decoder_engine import build_decoder_engines

    text = _text(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=2,
        vocab_size=128,
        max_position_embeddings=64,
    )
    scales = {f"layer.{layer}.{stem}": 0.02 for layer in range(2) for stem in STEMS}
    scales["layer.1.w_down"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda config, norm: scales)
    recipe = decoder_quantization(text, np.ones(128, np.float32), "fp8")
    assert len(recipe.input_scales) == 13
    config = SimpleNamespace(text=text)
    rows, half = 3, text.head_dim // 2
    angles = torch.arange(rows, device="cuda")[:, None] * torch.ones(half, device="cuda")
    inputs = {
        "inputs_embeds": torch.randn(rows, text.hidden_size, device="cuda"),
        "rotary_cos": torch.cos(angles).contiguous(),
        "rotary_sin": torch.sin(angles).contiguous(),
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    logits = {}
    for name, quant in (("bf16", None), ("fp8", recipe)):
        prefill, _ = build_decoder_engines(
            _TinyCheckpoint(text), config, "bf16", 16, verbose=False, quant=quant
        )
        engine = runtime.deserialize_cuda_engine(prefill)
        context = engine.create_execution_context()
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                dtype = torch.float32 if key == "logits" else torch.bfloat16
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
    assert torch.isfinite(logits["fp8"]).all()
    cosine = torch.nn.functional.cosine_similarity(logits["fp8"], logits["bf16"], dim=0)
    assert cosine > 0.98, float(cosine)


def test_calibration_tool_reads_jsonl_samples(tmp_path, monkeypatch, capsys):
    samples = tmp_path / "samples.jsonl"
    samples.write_text(json.dumps({"image": "a.png", "prompt": "Read.", "suffix": "text"}) + "\n")
    seen = {}

    def fake_calibrate(model_dir, rows, out):
        seen.update(model_dir=model_dir, rows=rows, out=out)
        return {"scales": {"layer.0.w_q": 0.1, "layer.0.w_down": None}}, {}

    monkeypatch.setattr(calibrate_scales, "calibrate", fake_calibrate)
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibrate_scales",
            "--model-dir",
            str(tmp_path),
            "--samples",
            str(samples),
            "--out",
            str(tmp_path / "out.json"),
        ],
    )
    calibrate_scales.main()
    assert seen["rows"] == [{"image": "a.png", "prompt": "Read.", "suffix": "text"}]
    assert "wrote 2 scales (1 outliers)" in capsys.readouterr().out
