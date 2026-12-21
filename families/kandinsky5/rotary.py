# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the publisher's separately rounded FP32 rotary dot products."""

import ctypes
from functools import cache
from importlib import metadata
from pathlib import Path

from tensorrt_model_connect.build import cmake_prefixes
from tensorrt_model_connect.byok import add_kernel


@cache
def _register_rotary():
    roots = list(cmake_prefixes())
    try:
        distribution = metadata.distribution("tensorrt-model-connect")
        roots.append(Path(distribution.locate_file("tensorrt_model_connect/bin")))
    except metadata.PackageNotFoundError:
        pass
    for root in roots:
        library = root / "libtrtmc_model_kandinsky5.so"
        if library.is_file():
            native = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_GLOBAL)
            register = native.trtmc_kandinsky5_register_rotary
            register.argtypes = []
            register.restype = ctypes.c_char_p
            error = register()
            if error:
                raise RuntimeError(error.decode("utf-8", errors="replace"))
            return root / "libtrtmc_byok_tvm_ffi.so", native
    raise FileNotFoundError("Kandinsky 5 requires its native model library and TVM-FFI BYOK")


def rotary_reductions(path):
    import onnx

    model = onnx.load(path, load_external_data=False)
    producers = {output: node for node in model.graph.node for output in node.output}
    reductions = {}
    for cast in model.graph.node:
        if cast.op_type != "Cast" or not any(
            attr.name == "to" and attr.i == onnx.TensorProto.BFLOAT16 for attr in cast.attribute
        ):
            continue
        reshape = producers.get(cast.input[0])
        if reshape is None or reshape.op_type != "Reshape":
            continue
        reduction = producers.get(reshape.input[0])
        if reduction is None or reduction.op_type != "ReduceSum":
            continue
        product = producers.get(reduction.input[0])
        if product is not None and product.op_type == "Mul":
            reductions[reduction.output[0]] = tuple(product.input)
    return reductions


def bind_rotary(network, path, expected_count):
    reductions = rotary_reductions(path)
    if len(reductions) != expected_count:
        raise ValueError(
            f"Kandinsky 5 expected {expected_count} rotary reductions, found {len(reductions)}"
        )

    consumed = {name: [] for name in reductions}
    tensors = {network.get_input(i).name: network.get_input(i) for i in range(network.num_inputs)}
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        for i in range(layer.num_outputs):
            tensor = layer.get_output(i)
            tensors[tensor.name] = tensor
        for i in range(layer.num_inputs):
            tensor = layer.get_input(i)
            if tensor is not None and tensor.name in consumed:
                consumed[tensor.name].append((layer, i))

    plugin, _ = _register_rotary()
    output_shape = [{"input": 1, "axis": axis} for axis in range(4)] + [2]
    for reduction, (table_name, values_name) in reductions.items():
        table = tensors.get(table_name)
        values = tensors.get(values_name)
        if (
            not consumed[reduction]
            or table is None
            or values is None
            or len(table.shape) != 6
            or len(values.shape) != 6
        ):
            raise ValueError(f"Kandinsky 5 could not bind rotary reduction {reduction}")
        (rotated,) = add_kernel(
            network,
            plugin_library=plugin,
            kernel_name="kandinsky5.rotary_fp32_v1",
            inputs=[table, values],
            output_specs=[{"dims": output_shape, "dtype": "float32"}],
        )
        for layer, index in consumed[reduction]:
            layer.set_input(index, rotated)
