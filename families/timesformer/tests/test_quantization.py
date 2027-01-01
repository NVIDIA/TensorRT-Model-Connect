# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization and build-time calibration of the TimeSformer family."""

import ml_dtypes
import numpy as np
import pytest

from families.timesformer import quantization as q
from families.timesformer.model import CONFIG, PROCESSOR, weight_shapes

SMALL = {
    **CONFIG,
    "image_size": 16,
    "patch_size": 4,
    "num_frames": 8,
    "hidden_size": 32,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
}


def test_fp8_weight_round_trip_and_scale():
    weight = np.linspace(-3.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (8, 8)
    assert scale == pytest.approx(3.0 / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 has 3 mantissa bits: relative error at most 2**-4.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2.0**-4 + 1e-6)


def test_fp8_weight_scale_floor_and_nonfinite():
    _, scale = q.quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert scale == q.WEIGHT_SCALE_FLOOR
    with pytest.raises(ValueError, match="finite"):
        q.quantize_fp8_weight(np.full((2, 2), np.inf, np.float32))


def test_recipe_names_checkpoint_projections():
    names = q.projections(CONFIG)
    assert len(names) == 84 == len(set(names))
    shapes = weight_shapes(CONFIG, 400)
    assert all(name + ".weight" in shapes for name in names)
    # Embedding, norms and classifier stay unquantized.
    assert not any("embeddings" in name or "classifier" in name for name in names)


def test_calibration_clip_matches_reference_processor():
    from PIL import Image
    from transformers import VideoMAEImageProcessor

    processor = VideoMAEImageProcessor(
        **{key: value for key, value in PROCESSOR.items() if key != "image_processor_type"}
    )
    images = []
    for path in q.CALIBRATION_FRAMES:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    expected = processor(images, return_tensors="np").pixel_values[0]
    actual = q.load_clip(q.CALIBRATION_FRAMES, CONFIG, PROCESSOR)
    assert actual.shape == expected.shape == (8, 3, 224, 224)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def _small_reference():
    import torch
    from transformers import TimesformerConfig, TimesformerForVideoClassification

    torch.manual_seed(7)
    model = TimesformerForVideoClassification(TimesformerConfig(**SMALL, num_labels=5)).eval()
    weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    assert {name: value.shape for name, value in weights.items()} == weight_shapes(SMALL, 5)
    return model, weights


def test_calibration_forward_records_the_reference_projection_inputs():
    import torch

    model, weights = _small_reference()
    pixels = torch.randn((1, 8, 3, 16, 16), generator=torch.Generator().manual_seed(3))
    expected = {}
    hooks = []
    names = set(q.projections(SMALL))
    for name, module in model.named_modules():
        if name in names:
            hooks.append(
                module.register_forward_pre_hook(
                    lambda _, args, name=name: expected.__setitem__(
                        name, float(args[0].abs().max())
                    )
                )
            )
    with torch.inference_mode():
        model(pixels)
    for hook in hooks:
        hook.remove()
    actual = {}
    with torch.inference_mode():
        q._forward(
            weights,
            SMALL,
            pixels[0],
            lambda name, x: actual.__setitem__(name, float(x.abs().max())),
        )
    assert actual.keys() == expected.keys() == names
    for name in names:
        assert actual[name] == pytest.approx(expected[name], rel=1e-5)


def test_calibrate_returns_a_positive_scale_per_projection(monkeypatch):
    _, weights = _small_reference()
    clip = np.random.default_rng(0).standard_normal((8, 3, 16, 16)).astype(np.float32)
    monkeypatch.setattr(q, "load_clip", lambda paths, config, processor: clip)
    scales = q.calibrate(weights, SMALL, PROCESSOR)
    assert scales.keys() == set(q.projections(SMALL))
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_rejects_other_quantization():
    with pytest.raises(NotImplementedError, match="nvfp4"):
        q.make_quant_context({}, CONFIG, PROCESSOR, "nvfp4")


def test_fp8_requires_fp16_precision(tmp_path):
    import json
    from pathlib import Path

    from tensorrt_model_connect import BuildRequest

    from families.timesformer.model import build

    manifest = Path(__file__).parent / "manifests" / "timesformer-base-finetuned-k400-fp8.json"
    assert json.loads(manifest.read_text())["precision"] == "fp16"
    request = BuildRequest(
        tmp_path,
        tmp_path / "model.bundle",
        "timesformer",
        "video_classification",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="requires precision fp16"):
        build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_tracks_reference(monkeypatch):
    import json

    import tensorrt as trt
    import torch

    from families.timesformer.graph import compile_engine

    model, weights = _small_reference()
    clip = torch.randn((8, 3, 16, 16), generator=torch.Generator().manual_seed(5))
    monkeypatch.setattr(q, "load_clip", lambda paths, config, processor: clip.numpy())
    with torch.inference_mode():
        expected = model(clip.unsqueeze(0)).logits.numpy()
    context = q.make_quant_context(weights, SMALL, PROCESSOR, "fp8")
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))

    def run(quant):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(SMALL, weights, precision="fp16", quant=quant)
        )
        execution = engine.create_execution_context()
        pixels = clip.contiguous().cuda()
        output = torch.empty((1, 5), dtype=torch.float32, device="cuda")
        assert execution.set_tensor_address("pixel_values", pixels.data_ptr())
        assert execution.set_tensor_address("logits", output.data_ptr())
        assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        inspector = engine.create_engine_inspector()
        layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        return output.cpu().numpy(), json.loads(layers)

    logits, info = run(context)
    error = float(np.max(np.abs(logits - expected)))
    print("tiny fp8 error", error, "scale", float(np.max(np.abs(expected))))
    assert "FP8" in json.dumps(info).upper() or "E4M3" in json.dumps(info).upper()
    clipped = q.QuantContext({name: value * 0.1 for name, value in context.input_scales.items()})
    broken, _ = run(clipped)
    broken_error = float(np.max(np.abs(broken - expected)))
    print("tiny fp8 x0.1 error", broken_error)
    assert np.isfinite(logits).all()
    assert error < broken_error
