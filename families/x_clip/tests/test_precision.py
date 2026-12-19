# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.x_clip.graph import Graph


class ArrayOperations:
    """Evaluate the small graph used for embedding normalization on the host."""

    @staticmethod
    def _layer(value):
        return SimpleNamespace(get_output=lambda index: value)

    def add_unary(self, value, mode):
        operation = {"ABS": np.abs, "SQRT": np.sqrt}[mode.name]
        return self._layer(operation(value))

    def add_reduce(self, value, mode, axes, keep_dims):
        operation = {"MAX": np.max, "SUM": np.sum}[mode.name]
        return self._layer(operation(value, axis=axes.bit_length() - 1, keepdims=keep_dims))

    def add_elementwise(self, left, right, mode):
        operation = {"PROD": np.multiply, "DIV": np.divide}[mode.name]
        return self._layer(operation(left, right))


@pytest.mark.parametrize("scale", [1e20, 1e-24])
def test_embedding_norm_scales_before_squaring(scale):
    direction = np.array([[[3, -4]]], dtype=np.float32) * np.float32(scale)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        normalized = Graph(ArrayOperations(), {}).unit_vector(direction)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized, [[[0.6, -0.8]]], rtol=0, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_encoder_block_tracks_fp32():
    """One fp16 encoder block (norms in fp32) gives the fp32 block's rows closely."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    width, rows, prefix = 48, 7, "block."
    rng = np.random.default_rng(0)
    weights = {}
    for name in ("layer_norm1", "layer_norm2"):
        weights[f"{prefix}{name}.weight"] = np.ones(width, np.float32)
        weights[f"{prefix}{name}.bias"] = rng.normal(0, 0.05, width).astype(np.float32)
    for name, shape in (
        ("self_attn.q_proj", (width, width)),
        ("self_attn.k_proj", (width, width)),
        ("self_attn.v_proj", (width, width)),
        ("self_attn.out_proj", (width, width)),
        ("mlp.fc1", (4 * width, width)),
        ("mlp.fc2", (width, 4 * width)),
    ):
        weights[f"{prefix}{name}.weight"] = rng.normal(0, 0.05, shape).astype(np.float32)
        weights[f"{prefix}{name}.bias"] = rng.normal(0, 0.05, shape[0]).astype(np.float32)
    source = rng.normal(0, 1, (1, rows, width)).astype(np.float32)
    outputs = []
    for work, work_trt in ((np.float32, trt.float32), (np.float16, trt.float16)):
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph = Graph(network, weights, work)
        x = graph.cast(network.add_input("x", trt.float32, source.shape), work_trt)
        y = graph.encoder_mlp(graph.encoder_attention(x, prefix, 4), prefix)
        y = graph.cast(y, trt.float32)
        y.name = "y"
        network.mark_output(y)
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        assert plan is not None
        context = trt.Runtime(logger).deserialize_cuda_engine(plan).create_execution_context()
        inp = torch.from_numpy(source).cuda()
        out = torch.empty(source.shape, device="cuda")
        context.set_tensor_address("x", inp.data_ptr())
        context.set_tensor_address("y", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out.reshape(-1))
    assert torch.isfinite(outputs[1]).all()
    assert torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item() > 0.999
