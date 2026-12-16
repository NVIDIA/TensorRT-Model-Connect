# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the safe EdgeTAM ONNX external-data archive loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from families.edgetam.weights import (  # noqa: E402
    OnnxArchive,
    _validate_io_spec,
    load_onnx_archive,
    validate_decoder_topology,
)


def _make_external_model(
    path: Path,
    location: str,
    values: np.ndarray,
    *,
    offset: int = 0,
    length: int | None = None,
) -> None:
    tensor = TensorProto()
    tensor.name = "w"
    tensor.data_type = TensorProto.FLOAT
    tensor.dims.extend(values.shape)
    tensor.data_location = TensorProto.EXTERNAL
    for k, v in (
        ("location", location),
        ("offset", str(offset)),
        ("length", str(values.nbytes if length is None else length)),
    ):
        entry = tensor.external_data.add()
        entry.key = k
        entry.value = v

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, list(values.shape))
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, list(values.shape))
    node = helper.make_node("Add", ["x", "w"], ["y"], name="add0")
    graph = helper.make_graph([node], "g", [x], [y], initializer=[tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, str(path))


def test_load_onnx_archive_reads_symlinked_external_data(tmp_path: Path) -> None:
    blob_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snap"
    blob_dir.mkdir()
    snap_dir.mkdir()

    arr = np.array([1.25, -2.5, 3.0, 4.5], dtype=np.float32)
    blob_path = blob_dir / "raw_weights"
    blob_path.write_bytes(b"\x00" * 16 + arr.tobytes())
    (snap_dir / "model.onnx_data").symlink_to(blob_path)
    model_path = snap_dir / "model.onnx"
    _make_external_model(model_path, "model.onnx_data", arr, offset=16)

    archive = load_onnx_archive(model_path, "model.onnx_data")
    loaded = archive.named("w", (4,))
    np.testing.assert_array_equal(loaded, arr)


def test_load_onnx_archive_rejects_path_traversal(tmp_path: Path) -> None:
    arr = np.array([1.0, 2.0], dtype=np.float32)
    (tmp_path / "secret.bin").write_bytes(arr.tobytes())
    model_path = tmp_path / "model.onnx"
    _make_external_model(model_path, "../secret.bin", arr)

    with pytest.raises(ValueError, match="invalid ONNX external-data location"):
        load_onnx_archive(model_path, "model.onnx_data")


def test_load_onnx_archive_rejects_out_of_bounds_and_nan(tmp_path: Path) -> None:
    arr = np.array([1.0, 2.0], dtype=np.float32)
    (tmp_path / "model.onnx_data").write_bytes(arr.tobytes())
    model_path = tmp_path / "model.onnx"
    _make_external_model(model_path, "model.onnx_data", arr, offset=4)
    with pytest.raises(ValueError, match="exceeds"):
        load_onnx_archive(model_path, "model.onnx_data")

    bad = np.array([1.0, np.nan], dtype=np.float32)
    (tmp_path / "model.onnx_data").write_bytes(bad.tobytes())
    _make_external_model(model_path, "model.onnx_data", bad, offset=0)
    with pytest.raises(ValueError, match="non-finite"):
        load_onnx_archive(model_path, "model.onnx_data")


def _make_valid_decoder_archive(
    tmp_path: Path,
    *,
    upscale_eps: float = 1e-6,
    softmax_axis: int | None = -1,
    opset: int = 18,
    slice_start: int = 1,
    slice_start_dtype: type = np.int64,
    slice_end: int = 9223372036854775807,
    num_mask_heads: int = 4,
    concat_axis: int = 2,
    deconv_stride: int = 2,
    known_scores_rank: bool = True,
) -> OnnxArchive:
    ln_names = [
        ("/mask_decoder/transformer/layers.0/layer_norm1/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.0/layer_norm2/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.0/layer_norm3/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.0/layer_norm4/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.1/layer_norm1/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.1/layer_norm2/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.1/layer_norm3/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layers.1/layer_norm4/LayerNormalization", 1e-5),
        ("/mask_decoder/transformer/layer_norm_final_attn/LayerNormalization", 1e-5),
        ("/mask_decoder/upscale_layer_norm/LayerNormalization", upscale_eps),
    ]
    sm_names = [
        "/mask_decoder/transformer/layers.0/self_attn/Softmax",
        "/mask_decoder/transformer/layers.0/cross_attn_token_to_image/Softmax",
        "/mask_decoder/transformer/layers.0/cross_attn_image_to_token/Softmax",
        "/mask_decoder/transformer/layers.1/self_attn/Softmax",
        "/mask_decoder/transformer/layers.1/cross_attn_token_to_image/Softmax",
        "/mask_decoder/transformer/layers.1/cross_attn_image_to_token/Softmax",
        "/mask_decoder/transformer/final_attn_token_to_image/Softmax",
    ]
    nodes = [
        helper.make_node(
            "LayerNormalization", ["a", "w", "b"], [f"ln_{i}"], name=nm, axis=-1, epsilon=eps
        )
        for i, (nm, eps) in enumerate(ln_names)
    ]
    for i, nm in enumerate(
        ("/mask_decoder/upscale_conv1/ConvTranspose", "/mask_decoder/upscale_conv2/ConvTranspose")
    ):
        nodes.append(
            helper.make_node(
                "ConvTranspose",
                ["a", "w", "b"],
                [f"dc_{i}"],
                name=nm,
                kernel_shape=[2, 2],
                strides=[deconv_stride, deconv_stride],
                pads=[0, 0, 0, 0],
                dilations=[1, 1],
                group=1,
            )
        )
    for i, nm in enumerate(sm_names):
        kwargs = {"axis": softmax_axis} if softmax_axis is not None else {}
        nodes.append(helper.make_node("Softmax", ["scores"], [f"sm_{i}"], name=nm, **kwargs))

    nodes.extend(
        [
            helper.make_node(
                "Sigmoid",
                ["iou_in"],
                ["/mask_decoder/iou_prediction_head/Sigmoid_output_0"],
                name="/mask_decoder/iou_prediction_head/Sigmoid",
            ),
            *[
                helper.make_node(
                    "Unsqueeze",
                    [f"raw_head_{k}", "s_axis"],
                    [f"head_{k}"],
                    name=f"/mask_decoder/Unsqueeze_{12 + k}",
                )
                for k in range(num_mask_heads)
            ],
            helper.make_node(
                "Concat",
                [f"head_{k}" for k in range(num_mask_heads)],
                ["h"],
                name="/mask_decoder/Concat_16",
                axis=concat_axis,
            ),
            helper.make_node(
                "MatMul",
                ["h", "u"],
                ["/mask_decoder/MatMul_output_0"],
                name="/mask_decoder/MatMul",
            ),
            helper.make_node(
                "Reshape",
                ["/mask_decoder/MatMul_output_0", "sh"],
                ["/mask_decoder/Reshape_14_output_0"],
                name="/mask_decoder/Reshape_14",
            ),
            helper.make_node(
                "Slice",
                ["/mask_decoder/Reshape_14_output_0", "s_start", "s_end", "s_axis", "s_step"],
                ["pred_masks"],
                name="/mask_decoder/Slice_13",
            ),
            helper.make_node(
                "Slice",
                [
                    "/mask_decoder/iou_prediction_head/Sigmoid_output_0",
                    "s_start",
                    "s_end",
                    "s_axis",
                    "s_step",
                ],
                ["iou_scores"],
                name="/mask_decoder/Slice_14",
            ),
            helper.make_node(
                "Add",
                ["o0", "o1"],
                ["object_score_logits"],
                name="/mask_decoder/pred_obj_score_head/proj_out/Add",
            ),
        ]
    )
    arrays = {
        "s_start": np.array([slice_start], dtype=slice_start_dtype),
        "s_end": np.array([slice_end], dtype=np.int64),
        "s_axis": np.array([2], dtype=np.int64),
        "s_step": np.array([1], dtype=np.int64),
        "mask_decoder.iou_prediction_head.proj_out.bias": np.zeros((4,), dtype=np.float32),
    }
    graph_inputs = (
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 8, 8, 4096])]
        if known_scores_rank
        else []
    )
    graph = helper.make_graph(
        nodes,
        "valid_dec",
        graph_inputs,
        [helper.make_tensor_value_info("pred_masks", TensorProto.FLOAT, [1, 1, 3, 256, 256])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return OnnxArchive(
        path=tmp_path / "dec.onnx",
        model=model,
        nodes={n.name: n for n in model.graph.node},
        node_list=tuple(model.graph.node),
        arrays=arrays,
    )


def test_validate_decoder_topology_rejects_mutated_ops_and_attrs(tmp_path: Path) -> None:
    validate_decoder_topology(_make_valid_decoder_archive(tmp_path))

    bad_node = helper.make_node("Elu", ["a"], ["b"], name="unexpected_elu")
    graph = helper.make_graph(
        [bad_node],
        "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    archive = OnnxArchive(
        path=tmp_path / "dec.onnx",
        model=model,
        nodes={bad_node.name: bad_node},
        node_list=(bad_node,),
        arrays={},
    )
    with pytest.raises(ValueError, match="unsupported operations"):
        validate_decoder_topology(archive)

    with pytest.raises(ValueError, match="epsilon=0.001"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, upscale_eps=1e-3))

    with pytest.raises(ValueError, match="Softmax .* axis=2"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, softmax_axis=2))
    with pytest.raises(ValueError, match="Softmax .* axis=1"):
        validate_decoder_topology(
            _make_valid_decoder_archive(tmp_path, softmax_axis=None, opset=12)
        )

    with pytest.raises(ValueError, match="Slice .* channels \\[1, 2, 3\\]"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, slice_start=0))
    with pytest.raises(ValueError, match="integer dtype"):
        validate_decoder_topology(
            _make_valid_decoder_archive(tmp_path, slice_start=1, slice_start_dtype=np.float32)
        )
    with pytest.raises(ValueError, match="Slice .* channels \\[1, 2, 3\\]"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, slice_end=3))
    with pytest.raises(ValueError, match="Concat_16 must concatenate 4"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, num_mask_heads=5))
    with pytest.raises(ValueError, match="Concat_16 must concatenate on axis 2"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, concat_axis=1))
    with pytest.raises(ValueError, match="input rank could not be inferred"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, known_scores_rank=False))

    with pytest.raises(ValueError, match="ConvTranspose attrs"):
        validate_decoder_topology(_make_valid_decoder_archive(tmp_path, deconv_stride=4))


def test_validate_io_spec_rejects_wrong_dtype_shape_and_batch() -> None:
    good_concrete = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 1024, 1024])
    ]
    good_dynamic = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch", 3, 1024, 1024])
    ]
    spec = {"pixel_values": (TensorProto.FLOAT, ("batch", 3, 1024, 1024))}
    _validate_io_spec(good_concrete, spec, "in")
    _validate_io_spec(good_dynamic, spec, "in")

    bad_batch = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [2, 3, 1024, 1024])
    ]
    with pytest.raises(ValueError, match="batch dim 0 must be dynamic or 1, got 2"):
        _validate_io_spec(bad_batch, spec, "in")

    bad_dtype = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT16, [1, 3, 1024, 1024])
    ]
    with pytest.raises(ValueError, match="elem_type"):
        _validate_io_spec(bad_dtype, spec, "in")

    bad_shape = [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 512, 512])]
    with pytest.raises(ValueError, match="dim 2 must be 1024"):
        _validate_io_spec(bad_shape, spec, "in")
