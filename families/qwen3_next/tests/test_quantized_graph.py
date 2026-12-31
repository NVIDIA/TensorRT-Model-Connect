# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT decodes the FP8 expert bank and dense weights to the exact host values."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from families.qwen3_next import quantization as q

EXPERTS, ROWS, COLUMNS = 4, 128, 256


def write_checkpoint(root, tensors):
    """Write one safetensors shard from {name: (dtype, shape, bytes)}."""
    header, payload = {}, b""
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload += data
    encoded = json.dumps(header).encode()
    (root / "part.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "part.safetensors" for name in tensors}})
    )


def bf16(values):
    """Round FP32 to BF16 by truncation; return (bytes, the FP32 values kept)."""
    bits = (np.ascontiguousarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return bits.tobytes(), (bits.astype(np.uint32) << 16).view(np.float32)


def decode(tmp_path, tensors, quantization, dense=None):
    import tensorrt as trt
    from families.qwen3_next.graph import Graph
    from families.qwen3_next.tests.gpu_runner import run
    from families.qwen3_next.weights import Weights

    write_checkpoint(tmp_path, tensors)
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, Weights(tmp_path), quantization)
    ids = network.add_input("ids", trt.int32, (3,))
    selected = graph.experts("p", "gate_proj", ids, SimpleNamespace(num_experts=EXPERTS))
    selected.name = "selected"
    network.mark_output(selected)
    if dense is not None:
        weight = graph.weight(dense, trt.float32)
        weight = graph.add(weight, graph.constant(np.zeros((1, 1))))
        weight.name = "dense"
        network.mark_output(weight)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    return run(bytes(plan), {"ids": np.array([3, 0, 2], np.int32)})


@pytest.mark.gpu
def test_fp8_expert_bank_and_dense_weights_decode_exactly(tmp_path):
    rng = np.random.default_rng(3)
    tensors, expected = {}, []
    codes = rng.integers(0, 0x7E, (EXPERTS + 1, ROWS, COLUMNS), dtype=np.uint8)
    codes |= rng.integers(0, 2, codes.shape, dtype=np.uint8) << 7
    for e in range(EXPERTS + 1):
        name = f"p.experts.{e}.gate_proj.weight" if e < EXPERTS else "dense.weight"
        data, scale = bf16(rng.uniform(1e-4, 1e-2, (ROWS // 128, COLUMNS // 128)))
        tensors[name] = ("F8_E4M3", (ROWS, COLUMNS), codes[e].tobytes())
        tensors[name + "_scale_inv"] = ("BF16", scale.shape, data)
        expected.append(q.dequantize_fp8(codes[e], scale))
    actual = decode(tmp_path, tensors, "fp8", dense="dense.weight")
    np.testing.assert_array_equal(actual["selected"], np.stack(expected)[[3, 0, 2]])
    np.testing.assert_array_equal(actual["dense"], expected[-1])


def test_fp8_weights_require_the_fp8_build(tmp_path):
    from families.qwen3_next.graph import Graph
    from families.qwen3_next.weights import Weights

    data, _ = bf16(np.ones((1, 2)))
    write_checkpoint(
        tmp_path,
        {"w": ("F8_E4M3", (128, 256), bytes(128 * 256)), "w_scale_inv": ("BF16", (1, 2), data)},
    )
    with pytest.raises(ValueError, match="require --quantization fp8"):
        Graph(None, Weights(tmp_path)).fp8_array("w")
    codes, scale = Graph(None, Weights(tmp_path), "fp8").fp8_array("w")
    assert codes.shape == (128, 256) and scale.tolist() == [[1, 1]]
