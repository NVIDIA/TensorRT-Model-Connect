# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests: fp16 and fp32 engines of a tiny random LW-DETR checkpoint agree."""

from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.lw_detr import model
from families.lw_detr.weights import tensor_shapes

from .test_weights import _tiny_checkpoint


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
    config, tensors = _tiny_checkpoint(tmp_path)
    shapes, counters = tensor_shapes(config)
    rng = np.random.default_rng(0)
    for name, shape in shapes.items():
        if name.endswith("running_var"):
            tensors[name] = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        else:
            tensors[name] = (0.2 * rng.standard_normal(shape)).astype(np.float32)
    save_file(tensors, tmp_path / "model.safetensors")
    return config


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
        image_height=None,
        image_width=None,
        verbose=False,
    )


def _run(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    buffers = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        assert engine.get_tensor_dtype(name) == trt.float32, name
        buffers[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        context.set_tensor_address(name, buffers[name].data_ptr())
    buffers["pixel_values"].copy_(torch.from_numpy(pixels))
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: buffers[name].cpu().numpy() for name in ("logits", "pred_boxes")}


@pytest.mark.gpu
def test_fp16_and_fp32_engines_agree(tmp_path):
    pytest.importorskip("torch")
    config = _random_checkpoint(tmp_path)
    pixels = (
        np.random.default_rng(1)
        .standard_normal((1, 3, config.input_height, config.input_width))
        .astype(np.float32)
    )
    outputs = {}
    for precision in ("fp32", "fp16"):
        writer = _Writer()
        model.build(_request(tmp_path, precision), writer)
        outputs[precision] = _run(writer.files["engine.plan"], pixels)
    for name in ("logits", "pred_boxes"):
        assert np.isfinite(outputs["fp16"][name]).all()
        np.testing.assert_allclose(
            outputs["fp16"][name], outputs["fp32"][name], atol=0.05, rtol=0.05
        )
