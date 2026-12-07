# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe ONNX weight-container loader for EdgeTAM.

Hugging Face Hub snapshot directories store LFS files as symlinks to the local
blob cache, which newer `onnx` external-data loaders reject. This module reads
the ONNX protobuf metadata (`load_external_data=False`), strictly verifies that
every external-data reference names the expected sibling `.onnx_data` file
without path traversal, validates byte bounds against file size before reading
only the declared tensor slice, and validates the decoder graph topology.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


_VISION_ONNX = Path("onnx/vision_encoder.onnx")
_VISION_DATA = "vision_encoder.onnx_data"
_DECODER_ONNX = Path("onnx/prompt_encoder_mask_decoder.onnx")
_DECODER_DATA = "prompt_encoder_mask_decoder.onnx_data"

_ALLOWED_DECODER_OPS = frozenset(
    {
        "Add",
        "Cast",
        "Clip",
        "Concat",
        "ConstantOfShape",
        "ConvTranspose",
        "Cos",
        "Div",
        "Equal",
        "Erf",
        "Expand",
        "Gather",
        "GreaterOrEqual",
        "LayerNormalization",
        "MatMul",
        "Mul",
        "Not",
        "OneHot",
        "Range",
        "Relu",
        "Reshape",
        "ScatterND",
        "Shape",
        "Sigmoid",
        "Sin",
        "Slice",
        "Softmax",
        "Sub",
        "Tile",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)


def _onnx_dtype_to_numpy(data_type: int) -> np.dtype:
    from onnx import TensorProto

    mapping = {
        TensorProto.FLOAT: np.dtype(np.float32),
        TensorProto.FLOAT16: np.dtype(np.float16),
        TensorProto.INT64: np.dtype(np.int64),
        TensorProto.INT32: np.dtype(np.int32),
        TensorProto.BOOL: np.dtype(np.bool_),
    }
    if data_type not in mapping:
        raise ValueError(f"unsupported ONNX initializer dtype code: {data_type}")
    return mapping[data_type]


def _validate_external_location(location: str, expected_filename: str) -> None:
    if not location or "/" in location or "\\" in location or location in {".", ".."}:
        raise ValueError(f"invalid ONNX external-data location: {location!r}")
    if location != expected_filename:
        raise ValueError(
            f"unexpected ONNX external-data file {location!r}, expected {expected_filename!r}"
        )


def _read_external_tensor(
    tensor: Any,
    onnx_dir: Path,
    expected_data_filename: str,
    handles: dict[str, tuple[BinaryIO, int]],
    stack: contextlib.ExitStack,
) -> np.ndarray:
    info = {entry.key: entry.value for entry in tensor.external_data}
    if "location" not in info:
        raise ValueError(f"ONNX external tensor {tensor.name!r} is missing 'location'")
    location = info["location"]
    _validate_external_location(location, expected_data_filename)

    if location not in handles:
        data_path = onnx_dir / location
        if not data_path.is_file():
            raise FileNotFoundError(f"missing ONNX external data file: {data_path}")
        file_size = data_path.stat().st_size
        handle = stack.enter_context(data_path.open("rb"))
        handles[location] = (handle, file_size)
    handle, file_size = handles[location]

    dtype = _onnx_dtype_to_numpy(tensor.data_type)
    dims = tuple(int(dim) for dim in tensor.dims)
    if any(dim < 0 for dim in dims):
        raise ValueError(f"ONNX tensor {tensor.name!r} has negative dimension {dims}")
    element_count = int(np.prod(dims, dtype=np.int64)) if dims else 1
    expected_bytes = element_count * dtype.itemsize

    try:
        offset = int(info.get("offset", "0"))
    except ValueError as exc:
        raise ValueError(f"ONNX tensor {tensor.name!r} has non-integer external offset") from exc
    if "length" in info:
        try:
            length = int(info["length"])
        except ValueError as exc:
            raise ValueError(
                f"ONNX tensor {tensor.name!r} has non-integer external length"
            ) from exc
    else:
        length = file_size - offset

    if offset < 0 or length < 0 or offset + length > file_size:
        raise ValueError(
            f"ONNX tensor {tensor.name!r} external slice [{offset}:{offset + length}] "
            f"exceeds {location} size {file_size}"
        )
    if length != expected_bytes:
        raise ValueError(
            f"ONNX tensor {tensor.name!r} external byte length {length} != "
            f"expected {expected_bytes} for shape {dims} dtype {dtype}"
        )
    handle.seek(offset)
    raw = handle.read(length)
    if len(raw) != length:
        raise ValueError(
            f"ONNX tensor {tensor.name!r} short read from {location}: got {len(raw)} of {length} bytes"
        )
    arr = np.frombuffer(raw, dtype=dtype, count=element_count).reshape(dims)
    return np.array(arr, copy=True, order="C")


@dataclass(frozen=True)
class OnnxArchive:
    """Validated ONNX graph structure and initializer arrays."""

    path: Path
    model: Any
    nodes: dict[str, Any]
    node_list: tuple[Any, ...]
    arrays: dict[str, np.ndarray]

    def named(
        self, name: str, expected_shape: tuple[int, ...], dtype: np.dtype = np.dtype(np.float32)
    ) -> np.ndarray:
        try:
            value = self.arrays[name]
        except KeyError as exc:
            raise KeyError(f"EdgeTAM archive {self.path.name} is missing tensor {name!r}") from exc
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"EdgeTAM tensor {name!r} has shape {tuple(value.shape)}, expected {expected_shape}"
            )
        if value.dtype != dtype:
            raise ValueError(f"EdgeTAM tensor {name!r} has dtype {value.dtype}, expected {dtype}")
        if np.issubdtype(dtype, np.floating) and not np.all(np.isfinite(value)):
            raise ValueError(f"EdgeTAM tensor {name!r} contains non-finite values")
        return value

    def node_parameter(
        self,
        node_name: str,
        input_index: int,
        expected_shape: tuple[int, ...],
        *,
        operation: str,
        dtype: np.dtype = np.dtype(np.float32),
    ) -> np.ndarray:
        try:
            node = self.nodes[node_name]
        except KeyError as exc:
            raise KeyError(
                f"EdgeTAM archive {self.path.name} is missing node {node_name!r}"
            ) from exc
        if node.op_type != operation:
            raise ValueError(
                f"EdgeTAM node {node_name!r} has op_type {node.op_type!r}, expected {operation!r}"
            )
        try:
            tensor_name = node.input[input_index]
        except IndexError as exc:
            raise ValueError(
                f"EdgeTAM node {node_name!r} has no input index {input_index}"
            ) from exc
        return self.named(tensor_name, expected_shape, dtype=dtype)


def load_onnx_archive(onnx_path: Path, expected_data_filename: str) -> OnnxArchive:
    """Load one ONNX model file and all initializers without following unsafe external paths."""
    import onnx
    from onnx import TensorProto, numpy_helper

    if not onnx_path.is_file():
        raise FileNotFoundError(f"EdgeTAM checkpoint is missing {onnx_path}")
    model = onnx.load(str(onnx_path), load_external_data=False)
    node_list = tuple(model.graph.node)
    nodes: dict[str, Any] = {}
    for node in node_list:
        if node.name in nodes:
            raise ValueError(
                f"EdgeTAM ONNX graph {onnx_path.name} has duplicate node {node.name!r}"
            )
        nodes[node.name] = node

    arrays: dict[str, np.ndarray] = {}
    with contextlib.ExitStack() as stack:
        handles: dict[str, tuple[BinaryIO, int]] = {}
        for tensor in model.graph.initializer:
            if tensor.name in arrays:
                raise ValueError(
                    f"EdgeTAM ONNX graph {onnx_path.name} has duplicate initializer {tensor.name!r}"
                )
            if tensor.data_location == TensorProto.EXTERNAL:
                arr = _read_external_tensor(
                    tensor, onnx_path.parent, expected_data_filename, handles, stack
                )
            else:
                arr = np.array(numpy_helper.to_array(tensor), copy=True, order="C")
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise ValueError(f"EdgeTAM initializer {tensor.name!r} contains non-finite values")
            arrays[tensor.name] = arr

    return OnnxArchive(
        path=onnx_path,
        model=model,
        nodes=nodes,
        node_list=node_list,
        arrays=arrays,
    )


def _node_attrs(node: Any) -> dict[str, Any]:
    import onnx

    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def validate_decoder_topology(archive: OnnxArchive) -> None:
    """Verify the decoder ONNX graph matches the TwoWay SAM2 topology lowered by graph.py."""
    unsupported_ops = sorted({n.op_type for n in archive.node_list} - _ALLOWED_DECODER_OPS)
    if unsupported_ops:
        raise ValueError(
            f"EdgeTAM decoder graph contains unsupported operations: {unsupported_ops}"
        )

    expected_lns: dict[str, float] = {
        "/mask_decoder/transformer/layers.0/layer_norm1/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.0/layer_norm2/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.0/layer_norm3/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.0/layer_norm4/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.1/layer_norm1/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.1/layer_norm2/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.1/layer_norm3/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layers.1/layer_norm4/LayerNormalization": 1e-5,
        "/mask_decoder/transformer/layer_norm_final_attn/LayerNormalization": 1e-5,
        "/mask_decoder/upscale_layer_norm/LayerNormalization": 1e-6,
    }
    actual_lns = {n.name: n for n in archive.node_list if n.op_type == "LayerNormalization"}
    if set(actual_lns) != set(expected_lns):
        raise ValueError(
            f"EdgeTAM decoder LayerNormalization set mismatch: got {sorted(actual_lns)}"
        )
    for name, expected_eps in expected_lns.items():
        attrs = _node_attrs(actual_lns[name])
        axis = int(attrs.get("axis", -1))
        eps = float(attrs.get("epsilon", 1e-5))
        if axis != -1 or not math.isclose(eps, expected_eps, rel_tol=1e-4, abs_tol=1e-9):
            raise ValueError(
                f"EdgeTAM decoder {name} has axis={axis}, epsilon={eps}; "
                f"expected axis=-1, epsilon={expected_eps}"
            )

    expected_deconvs = {
        "/mask_decoder/upscale_conv1/ConvTranspose",
        "/mask_decoder/upscale_conv2/ConvTranspose",
    }
    actual_deconvs = {n.name: n for n in archive.node_list if n.op_type == "ConvTranspose"}
    if set(actual_deconvs) != expected_deconvs:
        raise ValueError(
            f"EdgeTAM decoder ConvTranspose set mismatch: got {sorted(actual_deconvs)}"
        )
    for name, node in actual_deconvs.items():
        attrs = _node_attrs(node)
        if (
            tuple(int(v) for v in attrs.get("kernel_shape", ())) != (2, 2)
            or tuple(int(v) for v in attrs.get("strides", ())) != (2, 2)
            or tuple(int(v) for v in attrs.get("pads", (0, 0, 0, 0))) != (0, 0, 0, 0)
            or tuple(int(v) for v in attrs.get("dilations", (1, 1))) != (1, 1)
            or int(attrs.get("group", 1)) != 1
        ):
            raise ValueError(f"EdgeTAM decoder {name} has unsupported ConvTranspose attrs: {attrs}")

    expected_softmax = {
        "/mask_decoder/transformer/layers.0/self_attn/Softmax",
        "/mask_decoder/transformer/layers.0/cross_attn_token_to_image/Softmax",
        "/mask_decoder/transformer/layers.0/cross_attn_image_to_token/Softmax",
        "/mask_decoder/transformer/layers.1/self_attn/Softmax",
        "/mask_decoder/transformer/layers.1/cross_attn_token_to_image/Softmax",
        "/mask_decoder/transformer/layers.1/cross_attn_image_to_token/Softmax",
        "/mask_decoder/transformer/final_attn_token_to_image/Softmax",
    }
    actual_softmax = {n.name: n for n in archive.node_list if n.op_type == "Softmax"}
    if set(actual_softmax) != expected_softmax:
        raise ValueError(f"EdgeTAM decoder Softmax set mismatch: got {sorted(actual_softmax)}")

    default_opset = max(
        (int(o.version) for o in archive.model.opset_import if o.domain in ("", "ai.onnx")),
        default=18,
    )
    from onnx import shape_inference

    try:
        inferred = shape_inference.infer_shapes(archive.model, strict_mode=True)
    except Exception:
        inferred = shape_inference.infer_shapes(archive.model)
    inferred_ranks: dict[str, int] = {}
    for vi in (
        list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    ):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            inferred_ranks[vi.name] = len(vi.type.tensor_type.shape.dim)

    default_softmax_axis = -1 if default_opset >= 13 else 1
    for name, node in actual_softmax.items():
        attrs = _node_attrs(node)
        axis = int(attrs.get("axis", default_softmax_axis))
        if node.input[0] not in inferred_ranks:
            raise ValueError(f"EdgeTAM decoder Softmax {name} input rank could not be inferred")
        rank = inferred_ranks[node.input[0]]
        if rank != 4:
            raise ValueError(f"EdgeTAM decoder Softmax {name} expected rank-4 input, got {rank}")
        norm_axis = axis + rank if axis < 0 else axis
        if norm_axis != rank - 1:
            raise ValueError(
                f"EdgeTAM decoder Softmax {name} has axis={axis} (opset {default_opset}, "
                f"rank {rank}); expected key dimension axis -1 or {rank - 1}"
            )

    actual_sigmoids = {n.name for n in archive.node_list if n.op_type == "Sigmoid"}
    if actual_sigmoids != {"/mask_decoder/iou_prediction_head/Sigmoid"}:
        raise ValueError(f"EdgeTAM decoder Sigmoid set mismatch: got {sorted(actual_sigmoids)}")

    # Verify key output producers, Slice constants (channels 1..3), and mask dot product.
    producers = {out: n for n in archive.node_list for out in n.output if out}
    expected_producers = {
        "pred_masks": ("Slice", "/mask_decoder/Slice_13"),
        "iou_scores": ("Slice", "/mask_decoder/Slice_14"),
        "object_score_logits": ("Add", "/mask_decoder/pred_obj_score_head/proj_out/Add"),
    }
    for out_name, (op_type, node_name) in expected_producers.items():
        prod = producers.get(out_name)
        if prod is None or prod.op_type != op_type or prod.name != node_name:
            raise ValueError(
                f"EdgeTAM decoder output {out_name!r} producer mismatch: "
                f"expected {op_type}:{node_name}, "
                f"got {None if prod is None else f'{prod.op_type}:{prod.name}'}"
            )
    if producers["pred_masks"].input[0] != "/mask_decoder/Reshape_14_output_0":
        raise ValueError("EdgeTAM decoder pred_masks does not consume /mask_decoder/Reshape_14")
    if producers["iou_scores"].input[0] != "/mask_decoder/iou_prediction_head/Sigmoid_output_0":
        raise ValueError("EdgeTAM decoder iou_scores does not consume iou_prediction_head/Sigmoid")

    def _slice_int_vec(tensor_name: str, label: str, node_name: str) -> list[int]:
        if tensor_name not in archive.arrays:
            raise ValueError(f"EdgeTAM decoder Slice {node_name} {label} must be constant")
        arr = archive.arrays[tensor_name]
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"EdgeTAM decoder Slice {node_name} {label} must have integer dtype, got {arr.dtype}"
            )
        return [int(v) for v in arr.ravel()]

    def _check_head_slice(node: Any, expected_rank: int, source_channels: int) -> None:
        if len(node.input) < 4:
            raise ValueError(f"EdgeTAM decoder Slice {node.name} missing slice parameters")
        starts = _slice_int_vec(node.input[1], "starts", node.name)
        ends = _slice_int_vec(node.input[2], "ends", node.name)
        axes = _slice_int_vec(node.input[3], "axes", node.name)
        steps = (
            _slice_int_vec(node.input[4], "steps", node.name)
            if len(node.input) >= 5 and node.input[4]
            else [1]
        )
        if len(axes) != 1 or len(starts) != 1 or len(ends) != 1 or len(steps) != 1:
            raise ValueError(f"EdgeTAM decoder Slice {node.name} must slice one axis")
        norm_ax = axes[0] + expected_rank if axes[0] < 0 else axes[0]
        selected = list(range(*slice(starts[0], ends[0], steps[0]).indices(source_channels)))
        if norm_ax != 2 or selected != [1, 2, 3]:
            raise ValueError(
                f"EdgeTAM decoder Slice {node.name} must select channels [1, 2, 3] on axis 2, "
                f"got axis={axes[0]}, selected={selected} (source_channels={source_channels})"
            )

    concat_heads = archive.nodes.get("/mask_decoder/Concat_16")
    if concat_heads is None or concat_heads.op_type != "Concat" or len(concat_heads.input) != 4:
        raise ValueError("EdgeTAM decoder /mask_decoder/Concat_16 must concatenate 4 mask heads")
    concat_axis = int(_node_attrs(concat_heads).get("axis", 0))
    if concat_axis != 2:
        raise ValueError(
            f"EdgeTAM decoder /mask_decoder/Concat_16 must concatenate on axis 2, got {concat_axis}"
        )
    for inp_name in concat_heads.input:
        inp_prod = producers.get(inp_name)
        if inp_prod is None or inp_prod.op_type != "Unsqueeze":
            raise ValueError(
                f"EdgeTAM decoder /mask_decoder/Concat_16 input {inp_name!r} must come from Unsqueeze"
            )
    iou_bias = archive.arrays.get("mask_decoder.iou_prediction_head.proj_out.bias")
    if iou_bias is None or tuple(iou_bias.shape) != (4,):
        raise ValueError(
            "EdgeTAM decoder mask_decoder.iou_prediction_head.proj_out.bias must have shape (4,)"
        )
    _check_head_slice(
        producers["pred_masks"], expected_rank=5, source_channels=len(concat_heads.input)
    )
    _check_head_slice(
        producers["iou_scores"], expected_rank=3, source_channels=int(iou_bias.shape[0])
    )

    mask_mm = producers.get("/mask_decoder/MatMul_output_0")
    if mask_mm is None or mask_mm.op_type != "MatMul" or mask_mm.name != "/mask_decoder/MatMul":
        raise ValueError("EdgeTAM decoder is missing /mask_decoder/MatMul mask dot product")


def _validate_io_spec(
    values: Any,
    expected: dict[str, tuple[int, tuple[int | str | None, ...]]],
    label: str,
) -> None:
    actual = {v.name: v for v in values}
    if set(actual) != set(expected):
        raise ValueError(
            f"EdgeTAM {label} name mismatch: got {sorted(actual)}, expected {sorted(expected)}"
        )
    for name, (expected_dtype, expected_dims) in expected.items():
        tt = actual[name].type.tensor_type
        if tt.elem_type != expected_dtype:
            raise ValueError(
                f"EdgeTAM {label} {name!r} has elem_type {tt.elem_type}, expected {expected_dtype}"
            )
        dims = list(tt.shape.dim)
        if len(dims) != len(expected_dims):
            raise ValueError(
                f"EdgeTAM {label} {name!r} has rank {len(dims)}, expected {len(expected_dims)}"
            )
        for idx, exp in enumerate(expected_dims):
            if exp == "batch":
                if dims[idx].HasField("dim_value") and dims[idx].dim_value != 1:
                    raise ValueError(
                        f"EdgeTAM {label} {name!r} batch dim {idx} must be dynamic or 1, "
                        f"got {dims[idx].dim_value}"
                    )
            elif isinstance(exp, int):
                if not dims[idx].HasField("dim_value") or dims[idx].dim_value != exp:
                    raise ValueError(f"EdgeTAM {label} {name!r} dim {idx} must be {exp}")


def load_vision_archive(model_dir: Path) -> OnnxArchive:
    from onnx import TensorProto

    archive = load_onnx_archive(model_dir / _VISION_ONNX, _VISION_DATA)
    _validate_io_spec(
        archive.model.graph.input,
        {"pixel_values": (TensorProto.FLOAT, ("batch", 3, 1024, 1024))},
        "vision_encoder inputs",
    )
    _validate_io_spec(
        archive.model.graph.output,
        {
            "image_embeddings.0": (TensorProto.FLOAT, ("batch", 32, 256, 256)),
            "image_embeddings.1": (TensorProto.FLOAT, ("batch", 64, 128, 128)),
            "image_embeddings.2": (TensorProto.FLOAT, ("batch", 256, 64, 64)),
        },
        "vision_encoder outputs",
    )
    return archive


def load_decoder_archive(model_dir: Path) -> OnnxArchive:
    from onnx import TensorProto

    archive = load_onnx_archive(model_dir / _DECODER_ONNX, _DECODER_DATA)
    _validate_io_spec(
        archive.model.graph.input,
        {
            "input_points": (TensorProto.FLOAT, ("batch", 1, None, 2)),
            "input_labels": (TensorProto.INT64, ("batch", 1, None)),
            "input_boxes": (TensorProto.FLOAT, ("batch", None, 4)),
            "image_embeddings.0": (TensorProto.FLOAT, ("batch", 32, 256, 256)),
            "image_embeddings.1": (TensorProto.FLOAT, ("batch", 64, 128, 128)),
            "image_embeddings.2": (TensorProto.FLOAT, ("batch", 256, 64, 64)),
        },
        "decoder inputs",
    )
    _validate_io_spec(
        archive.model.graph.output,
        {
            "iou_scores": (TensorProto.FLOAT, ("batch", None, 3)),
            "pred_masks": (TensorProto.FLOAT, ("batch", None, None, None, None)),
            "object_score_logits": (TensorProto.FLOAT, ("batch", None, 1)),
        },
        "decoder outputs",
    )
    validate_decoder_topology(archive)
    return archive
