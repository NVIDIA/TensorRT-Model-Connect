# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.ace_step.precision import blocked_attention, normalized_kernel


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.bfloat16])
def test_weight_norm_uses_fp32_products_and_reduction(dtype):
    gain = np.array([[[5.0]]], dtype=dtype)
    direction = np.array([[[300.0, 3.125, 87.5]]], dtype=dtype)
    reference = direction.astype(np.float64)
    reference = 5.0 * reference / np.linalg.norm(reference)
    result = normalized_kernel(gain, direction)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, reference, rtol=2e-7, atol=0)


def test_sliding_attention_keeps_the_separation_boundary():
    blocked = blocked_attention(260, causal=False, window=128)
    assert not blocked[128, 0]
    assert not blocked[0, 128]
    assert blocked[129, 0]
    assert blocked[0, 129]


def _run(g, x, input_tensor):
    import torch
    import tensorrt as trt

    data = io.BytesIO()
    g.write(x, "out", data)
    runtime = trt.Runtime(g.logger)
    engine = runtime.deserialize_cuda_engine(data.getvalue())
    assert engine is not None
    context = engine.create_execution_context()
    output = torch.empty(tuple(engine.get_tensor_shape("out")), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("in", input_tensor.data_ptr())
    assert context.set_tensor_address("out", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.gpu
def test_rms_norm_widens_before_squaring():
    import torch

    from families.ace_step.graph import BF16, FP32, Graph

    weights = {"norm.weight": np.ones(8, dtype=np.float32)}
    g = Graph(weights, False)
    inp = g.net.add_input("in", FP32, (1, 1, 8))
    y = g.rms(g.cast(inp, BF16), "norm")
    # All squares fit in FP32. A BF16 square can overflow at float32's upper boundary
    # just like FP32, so the precision regression uses a representable nonuniform reduction.
    values = torch.tensor(
        [[[-37.5, 31.875, -21.375, 29.625, -36.5, 24.625, -11.625, -0.75]]], device="cuda"
    )
    rounded = values.bfloat16().float()
    expected = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    narrow_mean = rounded.square().bfloat16().float().mean(-1, keepdim=True)
    narrow = rounded * torch.rsqrt(narrow_mean + 1e-6)
    assert not torch.equal(expected.bfloat16(), narrow.bfloat16())
    np.testing.assert_array_equal(_run(g, y, values), expected.bfloat16().float().cpu().numpy())


@pytest.mark.trt
def test_flow_load_ignores_backup_shards(tmp_path, monkeypatch):
    from families.ace_step import engines

    transformer = tmp_path / "transformer"
    transformer.mkdir()
    first = transformer / "diffusion_pytorch_model-00001-of-00002.safetensors"
    second = transformer / "diffusion_pytorch_model-00002-of-00002.safetensors"
    for file in (
        first,
        second,
        transformer / "diffusion_pytorch_model-backup-of-00002.safetensors",
    ):
        file.touch()

    class WeightsChecked(Exception):
        pass

    def check_weights(*paths):
        assert paths == (first, second)
        raise WeightsChecked

    monkeypatch.setattr(engines, "read_weights", check_weights)
    with pytest.raises(WeightsChecked):
        engines.build_flow(tmp_path, None, 11, False)


@pytest.mark.trt
def test_dit_and_decoder_build_with_tf32(monkeypatch):
    import tensorrt as trt

    from families.ace_step import engines
    from families.ace_step.graph import Graph

    graphs = []

    class Recorder(Graph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            graphs.append(self)

    silence = np.zeros((1, 750, 64), dtype=ml_dtypes.bfloat16)
    monkeypatch.setattr(engines, "Graph", Recorder)
    monkeypatch.setattr(engines, "transformer_shards", lambda root: ())
    monkeypatch.setattr(engines, "read_weights", lambda *paths: {"silence_latent": silence})
    # The missing weights stop each build at its first projection, after the config is set.
    with pytest.raises(KeyError):
        engines.build_flow(Path("unused"), None, 11, False)
    with pytest.raises(KeyError):
        engines.build_decoder(Path("unused"), None, False)
    assert len(graphs) == 2
    assert all(graph.config.get_flag(trt.BuilderFlag.TF32) for graph in graphs)
    # Other graphs, such as the conditioner, keep strict FP32 for their FP32 islands.
    assert not Graph({}, False).config.get_flag(trt.BuilderFlag.TF32)
