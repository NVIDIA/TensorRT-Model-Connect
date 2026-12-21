# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the FP8 routed-expert option of the Unlimited-OCR decoder."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from families.unlimited_ocr import model  # noqa: E402
from families.unlimited_ocr.decoder import FP8_MAX, _decoder, _Graph, fp8_experts, write_plan  # noqa: E402

CONFIG = SimpleNamespace(
    num_attention_heads=2,
    head_dim=8,
    hidden_size=16,
    rms_norm_eps=1e-6,
    num_hidden_layers=2,
    mlp_layer_types=["dense", "sparse"],
    num_experts=4,
    num_experts_per_tok=2,
    routed_scaling_factor=1.5,
    rope_parameters={"rope_theta": 10000.0},
)


class _Weights:
    def __init__(self):
        rng = np.random.default_rng(0)
        hidden, inner, expert = CONFIG.hidden_size, 32, 8
        shapes = {"model.norm.weight": (hidden,), "lm_head.weight": (24, hidden)}
        for layer in range(CONFIG.num_hidden_layers):
            prefix = f"model.layers.{layer}"
            shapes[prefix + ".input_layernorm.weight"] = (hidden,)
            shapes[prefix + ".post_attention_layernorm.weight"] = (hidden,)
            for name in ("q", "k", "v", "o"):
                shapes[f"{prefix}.self_attn.{name}_proj.weight"] = (hidden, hidden)
            mlps = [(prefix + ".mlp", inner)]
            if CONFIG.mlp_layer_types[layer] == "sparse":
                shapes[prefix + ".mlp.gate.weight"] = (CONFIG.num_experts, hidden)
                mlps = [(f"{prefix}.mlp.experts.{e}", expert) for e in range(CONFIG.num_experts)]
                mlps.append((prefix + ".mlp.shared_experts", 2 * expert))
            for mlp, width in mlps:
                shapes[mlp + ".gate_proj.weight"] = (width, hidden)
                shapes[mlp + ".up_proj.weight"] = (width, hidden)
                shapes[mlp + ".down_proj.weight"] = (hidden, width)
        self.tensors = {
            name: rng.standard_normal(shape).astype(np.float32) * 0.1
            for name, shape in shapes.items()
        }

    def get_tensor(self, name):
        return self.tensors[name]


def _network(fp8):
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = _Graph(network, _Weights(), fp8)
    _decoder(graph, CONFIG, 32)
    return builder, network, graph


def _layers(network):
    return [network.get_layer(index) for index in range(network.num_layers)]


def test_fp8_expert_bytes_round_trip():
    values = np.random.default_rng(1).standard_normal((4, 8, 16)).astype(np.float32)
    data, scale = fp8_experts(values)
    assert data.dtype == np.uint8 and data.shape == values.shape
    assert scale == pytest.approx(np.abs(values).max() / FP8_MAX)
    restored = torch.from_numpy(data).view(torch.float8_e4m3fn).float().numpy() * scale
    assert np.abs(restored).max() == pytest.approx(np.abs(values).max(), rel=1e-6)
    assert np.abs(restored - values).max() <= np.abs(values).max() / 16


@pytest.mark.parametrize("values", [np.zeros((2, 2, 2)), np.full((2, 2, 2), np.inf)])
def test_fp8_expert_bytes_need_a_finite_scale(values):
    with pytest.raises(ValueError, match="finite, positive scale"):
        fp8_experts(values.astype(np.float32))


def test_fp8_quantizes_only_the_routed_experts():
    _, network, _ = _network(fp8=True)
    dequantize = [layer for layer in _layers(network) if layer.type == trt.LayerType.DEQUANTIZE]
    fp8 = [
        layer
        for layer in _layers(network)
        if layer.type == trt.LayerType.CONSTANT and layer.get_output(0).dtype == trt.DataType.FP8
    ]
    assert len(dequantize) == len(fp8) == 3  # gate, up and down stacks of the one MoE layer
    assert all(tuple(layer.get_output(0).shape)[0] == CONFIG.num_experts for layer in fp8)
    _, plain, _ = _network(fp8=False)
    assert not any(layer.type == trt.LayerType.DEQUANTIZE for layer in _layers(plain))


@pytest.mark.parametrize("quantization", ["nvfp4", "int8", "int4_awq"])
def test_unsupported_quantization_is_refused(quantization):
    request = SimpleNamespace(
        task="images_text_to_text",
        backend="trt",
        precision="fp32",
        dynamic_kv_cache=False,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=quantization,
        fp32_layers=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
    )
    with pytest.raises(ValueError, match="quantization=fp8"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_decoder_plan_builds_and_runs():
    output = io.BytesIO()
    write_plan(output, _Weights(), CONFIG, 32, False, fp8=True)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(output.getvalue())
    assert engine is not None
    context = engine.create_execution_context()
    buffers = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        dtype = torch.int32 if engine.get_tensor_dtype(name) == trt.int32 else torch.float32
        buffers[name] = torch.zeros(
            tuple(engine.get_tensor_shape(name)), dtype=dtype, device="cuda"
        )
        context.set_tensor_address(name, buffers[name].data_ptr())
    buffers["embedding"].normal_()
    buffers["attention_mask"].fill_(float("-inf"))
    buffers["attention_mask"][0] = 0
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isfinite(buffers["logits"]).all()
