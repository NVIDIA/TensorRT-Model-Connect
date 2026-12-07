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


def test_validate_decoder_topology_rejects_mutated_ops_and_attrs(tmp_path: Path) -> None:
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

    bad_ln = helper.make_node(
        "LayerNormalization",
        ["a", "w", "b"],
        ["y"],
        name="/mask_decoder/upscale_layer_norm/LayerNormalization",
        axis=-1,
        epsilon=1e-3,
    )
    graph2 = helper.make_graph(
        [bad_ln],
        "g2",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model2 = helper.make_model(graph2, opset_imports=[helper.make_opsetid("", 18)])
    archive2 = OnnxArchive(
        path=tmp_path / "dec2.onnx",
        model=model2,
        nodes={bad_ln.name: bad_ln},
        node_list=(bad_ln,),
        arrays={},
    )
    with pytest.raises(ValueError, match="LayerNormalization set mismatch"):
        validate_decoder_topology(archive2)


def test_validate_io_spec_rejects_wrong_dtype_and_shape() -> None:
    good = [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 1024, 1024])]
    _validate_io_spec(good, {"pixel_values": (TensorProto.FLOAT, (None, 3, 1024, 1024))}, "in")

    bad_dtype = [
        helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT16, [1, 3, 1024, 1024])
    ]
    with pytest.raises(ValueError, match="elem_type"):
        _validate_io_spec(
            bad_dtype, {"pixel_values": (TensorProto.FLOAT, (None, 3, 1024, 1024))}, "in"
        )

    bad_shape = [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 512, 512])]
    with pytest.raises(ValueError, match="dim 2 must be 1024"):
        _validate_io_spec(
            bad_shape, {"pixel_values": (TensorProto.FLOAT, (None, 3, 1024, 1024))}, "in"
        )
