# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU test: fp16 and fp32 engines of a small random Conditional DETR checkpoint agree."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.conditional_detr import model
from families.conditional_detr.checkpoint import read_config
from families.conditional_detr.weights import tensor_shapes

_HEIGHT, _WIDTH = 64, 96


class _Writer:
    def __init__(self):
        self.files = {}

    def set_header(self, **_):
        pass

    def add_bytes(self, name, data):
        self.files[name] = data

    def add_json(self, name, data):
        self.files[name] = data


def _random_checkpoint(tmp_path):
    config = {
        "model_type": "conditional_detr",
        "architectures": ["ConditionalDetrForObjectDetection"],
        "use_timm_backbone": True,
        "backbone": "resnet50",
        "num_channels": 3,
        "d_model": 32,
        "num_queries": 10,
        "id2label": {"0": "bag", "1": "bottom"},
        "encoder_layers": 1,
        "decoder_layers": 2,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 4,
        "encoder_ffn_dim": 64,
        "decoder_ffn_dim": 64,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    processor = {"size": {"shortest_edge": _HEIGHT, "longest_edge": _WIDTH}}
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    rng = np.random.default_rng(0)
    tensors = {}
    for name, shape in tensor_shapes(read_config(tmp_path)).items():
        if name.endswith("running_var"):
            value = rng.uniform(0.5, 1.5, shape)
        elif name.endswith(("running_mean", ".bias")):
            value = 0.1 * rng.standard_normal(shape)
        elif len(shape) == 1:  # norm scales
            value = rng.uniform(0.5, 1.5, shape)
        else:  # He-scaled weights keep the random activations in range
            value = rng.standard_normal(shape) * np.sqrt(2.0 / np.prod(shape[1:]))
        tensors[name] = value.astype(np.float32)
    save_file(tensors, tmp_path / "model.safetensors")


def _request(tmp_path, precision):
    return SimpleNamespace(
        model_dir=tmp_path,
        task="image_to_boxes",
        backend="trt",
        precision=precision,
        dynamic_kv_cache=False,
        max_sequence_length=1,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        video_num_frames=None,
        quantization=None,
        fp32_layers=(),
        mtp_seq_len=None,
        max_prefill_tokens=None,
        image_height=None,
        image_width=None,
        verbose=False,
    )


def _run(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    context.set_input_shape("pixel_values", pixels.shape)
    buffers = {"pixel_values": torch.from_numpy(pixels).cuda()}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        assert engine.get_tensor_dtype(name) == trt.float32, name
        if name != "pixel_values":
            shape = tuple(context.get_tensor_shape(name))
            buffers[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
        context.set_tensor_address(name, buffers[name].data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: buffers[name].cpu().numpy() for name in ("logits", "pred_boxes")}


@pytest.mark.gpu
def test_fp16_and_fp32_engines_agree(tmp_path):
    pytest.importorskip("torch")
    _random_checkpoint(tmp_path)
    pixels = np.random.default_rng(1).standard_normal((1, 3, _HEIGHT, _WIDTH)).astype(np.float32)
    outputs = {}
    for precision in ("fp32", "fp16"):
        writer = _Writer()
        model.build(_request(tmp_path, precision), writer)
        outputs[precision] = _run(writer.files["engine.plan"], pixels)
    for name in ("logits", "pred_boxes"):
        assert np.isfinite(outputs["fp16"][name]).all()
    probabilities = {key: 1 / (1 + np.exp(-value["logits"])) for key, value in outputs.items()}
    np.testing.assert_allclose(probabilities["fp16"], probabilities["fp32"], atol=0.02)
    np.testing.assert_allclose(
        outputs["fp16"]["pred_boxes"], outputs["fp32"]["pred_boxes"], atol=0.02
    )
