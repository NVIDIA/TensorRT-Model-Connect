# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the feature-engine convolutions: recipe, scale file, graph, build."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

torch = pytest.importorskip("torch")
trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, model as model_module, quantization  # noqa: E402
from ..native_graph import NativeGraph  # noqa: E402
from ..quantization import (  # noqa: E402
    eligible,
    feature_convolutions,
    feature_fp8_context,
    quantize_fp8_kernel,
    scale_key,
)


class _Tiny(torch.nn.Module):
    """A feature tower and a post module with eligible and ineligible convolutions."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.feature = torch.nn.Sequential(
            torch.nn.Conv2d(16, 32, 3, padding=1),  # eligible
            torch.nn.Conv2d(32, 32, 3, padding=1, groups=32),  # depthwise: fp16
            torch.nn.Conv2d(32, 48, 1),  # eligible
            torch.nn.Conv2d(48, 24, 1),  # 24 output channels: fp16
        )
        self.stem_2 = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.Conv2d(16, 16, 3))
        self.post = torch.nn.Conv2d(16, 16, 3)  # not in the feature engine
        self.eval()


def _names(model) -> list[str]:
    return list(feature_convolutions(model))


def _table(model, value: float = 0.01, null: tuple[str, ...] = ()) -> dict:
    return {name: (None if name in null else value) for name in _names(model)}


def _use(monkeypatch, table):
    monkeypatch.setattr(quantization, "load_activation_scales", lambda key: table)


def test_eligible_feature_convolutions() -> None:
    """2-D, ungrouped, channels multiple of 16, inside the feature engine only."""
    model = _Tiny()
    assert _names(model) == ["feature.0", "feature.2", "stem_2.1"]
    assert not eligible(model.feature[1]) and not eligible(model.feature[3])
    assert not eligible(torch.nn.Conv3d(16, 16, 3))


def test_kernel_scale_is_per_output_channel_amax() -> None:
    """Each output channel gets amax / 448; the bytes decode back to the kernel."""
    weight = np.random.default_rng(0).standard_normal((32, 16, 3, 3)).astype(np.float32)
    weight[3] *= 10.0
    packed, scale = quantize_fp8_kernel(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    np.testing.assert_allclose(scale, np.abs(weight).reshape(32, -1).max(1) / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None, None, None]
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07


def test_kernel_scale_floor_and_zero_channel() -> None:
    """A tiny channel uses the smallest normal fp16 scale; a zero channel gets scale 1."""
    weight = np.zeros((16, 16, 1, 1), np.float32)
    weight[1] = 1e-3
    _, scale = quantize_fp8_kernel(weight)
    assert scale[0] == 1.0 and scale[1] == pytest.approx(2.0**-14)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_kernel(np.full((16, 16, 1, 1), np.nan, np.float32))


def test_scale_key_names_the_profile_and_weights() -> None:
    """The key holds the build profile, the count and two kernel sums."""
    key = scale_key(feature_convolutions(_Tiny()))
    assert key.startswith("ffs-feature-704x704-d192-i8-c3-w")
    assert scale_key(feature_convolutions(_Tiny(seed=1))) != key


def test_context_pairs_scales_with_modules(monkeypatch) -> None:
    """Every eligible convolution gets its scale; a null entry stays fp16."""
    model = _Tiny()
    _use(monkeypatch, _table(model, null=("feature.2",)))
    ctx = feature_fp8_context(model, "fp8")
    assert ctx.input_scale(model.feature[0]) == pytest.approx(0.01)
    assert ctx.input_scale(model.feature[2]) is None
    assert ctx.input_scale(model.feature[1]) is None
    folded = SimpleNamespace(source=model.stem_2[1])
    assert ctx.input_scale(folded) == pytest.approx(0.01)


def test_missing_or_unknown_scale_is_refused(monkeypatch) -> None:
    """A missing eligible convolution or an extra name in the file is an error."""
    model = _Tiny()
    table = _table(model)
    del table["feature.0"]
    _use(monkeypatch, table)
    with pytest.raises(ValueError, match=r"feature\.0.*calibrate_fp8_scales\.py"):
        feature_fp8_context(model, "fp8")
    table = dict(_table(model), **{"feature.9": 0.01})
    _use(monkeypatch, table)
    with pytest.raises(ValueError, match=r"feature\.9"):
        feature_fp8_context(model, "fp8")


def test_bad_scale_and_other_formats_are_refused(monkeypatch) -> None:
    """A tiny scale, nvfp4 and an already-quantized checkpoint are refused."""
    model = _Tiny()
    _use(monkeypatch, _table(model, value=1e-9))
    with pytest.raises(ValueError, match="2\\*\\*-14"):
        feature_fp8_context(model, "fp8")
    with pytest.raises(NotImplementedError, match="fp8"):
        feature_fp8_context(model, "nvfp4")
    model.feature[0].register_buffer("weight_scale", torch.ones(1))
    _use(monkeypatch, _table(model))
    with pytest.raises(ValueError, match="already quantized"):
        feature_fp8_context(model, "fp8")


def test_unknown_checkpoint_names_the_calibration_tool() -> None:
    """A checkpoint without committed scales fails and names the tool."""
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        feature_fp8_context(_Tiny(), "fp8")


def test_committed_scales_are_positive_or_null() -> None:
    """The committed table has at least one scale and no value below the fp16 floor."""
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table
    for key, scales in table.items():
        assert key.startswith("ffs-feature-704x704-d192-i8-c")
        assert int(key.split("-c")[1].split("-")[0]) == len(scales)
        values = [value for value in scales.values() if value is not None]
        assert values and all(value >= 2.0**-14 for value in values)
        assert all(name.startswith(("feature.", "stem_2.")) for name in scales)


def test_outlier_rule() -> None:
    """A scale above 20x the median becomes null."""
    table, excluded = calibrate_fp8_scales.split_outlier_scales(
        {"feature.0": 0.01, "feature.1": 0.012, "feature.2": 0.5}
    )
    assert excluded == ["feature.2"] and table["feature.2"] is None
    assert table["feature.1"] == 0.012


def test_calibration_scenes_are_the_first_eight() -> None:
    """Calibration uses the first 8 Middlebury-Q scenes; the other 7 stay held out."""
    from .prepare_middlebury_q import SCENES

    assert calibrate_fp8_scales.CALIBRATION_SCENES == SCENES[:8]


def test_build_refuses_other_quantization(tmp_path: Path) -> None:
    """Only fp8 or none."""
    request = SimpleNamespace(
        mtp_seq_len=None,
        max_prefill_tokens=None,
        dynamic_kv_cache=False,
        context_parallel_size=1,
        task="stereo_disparity",
        image_height=None,
        image_width=None,
        video_num_frames=None,
        max_sequence_length=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        model_dir=str(tmp_path),
        precision="fp16",
        verbose=False,
        backend="trt",
    )
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model_module.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_convolution_graph_builds_and_matches() -> None:
    """The Q/DQ convolution builds with fp16 Dequantize layers and tracks the fp16 result."""
    import tensorrt as trt_module

    conv = torch.nn.Conv2d(16, 32, 3, padding=1).eval()
    logger = trt_module.Logger(trt_module.Logger.ERROR)
    builder = trt_module.Builder(logger)
    network = builder.create_network(
        1 << int(trt_module.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    graph = NativeGraph(network, trt_module, fp16=True)
    x = network.add_input("x", trt_module.float16, (1, 16, 8, 8))
    out = quantization.add_fp8_convolution(graph, x, conv, 4.0 / 448.0)
    assert out.dtype == trt_module.float16
    network.mark_output(out)
    dq = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt_module.LayerType.DEQUANTIZE
    ]
    assert len(dq) == 2 and all(layer.get_output(0).dtype == trt_module.float16 for layer in dq)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    engine = trt_module.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    inp = (torch.rand(1, 16, 8, 8) * 4 - 2).half().cuda()
    result = torch.empty(1, 32, 8, 8, dtype=torch.float16, device="cuda")
    context.set_tensor_address("x", inp.data_ptr())
    context.set_tensor_address(engine.get_tensor_name(1), result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    reference = conv.cuda()(inp.float())
    cosine = torch.nn.functional.cosine_similarity(
        result.float().flatten(), reference.flatten(), dim=0
    )
    assert float(cosine) > 0.995
