# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind FP32 operations whose rounding affects the publisher's guided replay."""

import ctypes
from functools import cache
from typing import NamedTuple

import numpy as np

from tensorrt_model_connect.byok import add_kernel

from .rotary import _register_rotary


class Operation(NamedTuple):
    kernel: str
    inputs: tuple
    extras: list | None = None
    transpose_weight: bool = False


@cache
def _register_precision():
    plugin, native = _register_rotary()
    register = native.trtmc_kandinsky5_register_precision
    register.argtypes = []
    register.restype = ctypes.c_char_p
    error = register()
    if error:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    return plugin


class _GraphBindings:
    def __init__(self, network, path):
        import onnx

        self.network = network
        self.path = path
        graph = onnx.load(path, load_external_data=False).graph
        self.nodes = graph.node
        self.producers = {result: node for node in self.nodes for result in node.output}
        self.initializers = {item.name: item for item in graph.initializer}
        self.arrays = []

    def constant(self, name):
        from onnx import numpy_helper

        while name in self.producers and self.producers[name].op_type == "Identity":
            name = self.producers[name].input[0]
        initializer = self.initializers.get(name)
        if initializer is None:
            node = self.producers.get(name)
            if node is None or node.op_type != "Constant":
                raise ValueError(f"Kandinsky 5 could not resolve constant {name}")
            (initializer,) = [attr.t for attr in node.attribute if attr.name == "value"]
        return numpy_helper.to_array(initializer, str(self.path.parent))

    def apply(self, operations):
        network = self.network
        tensors = {
            network.get_input(i).name: network.get_input(i) for i in range(network.num_inputs)
        }
        consumers = {result: [] for result in operations}
        constants = {}
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            for j in range(layer.num_outputs):
                output = layer.get_output(j)
                tensors[output.name] = output
            for j in range(layer.num_inputs):
                operand = layer.get_input(j)
                if operand is not None and operand.name in consumers:
                    consumers[operand.name].append((layer, j))

        def resolve(name, *, transpose=False):
            if not transpose and name in tensors:
                return tensors[name]
            key = (name, transpose)
            if key not in constants:
                value = self.constant(name)
                array = np.ascontiguousarray(value.T if transpose else value)
                self.arrays.append(array)
                constants[key] = network.add_constant(array.shape, array).get_output(0)
            return constants[key]

        plugin = _register_precision()
        for node in self.nodes:
            for name in node.output:
                if name not in operations:
                    continue
                operation = operations[name]
                if not consumers[name]:
                    raise ValueError(f"Kandinsky 5 precision output {name} has no consumers")
                inputs = [
                    resolve(value, transpose=index == 1 and operation.transpose_weight)
                    for index, value in enumerate(operation.inputs)
                ]
                shape = "same_as_input_0"
                if operation.kernel in ("linear", "unbiased_linear"):
                    shape = [
                        {"input": 0, "axis": index} for index in range(len(inputs[0].shape) - 1)
                    ]
                    shape.append({"input": 1, "axis": 0})
                if operation.kernel == "separate_mul_add":
                    expected_shape = tuple(tensors[name].shape)
                    index = next(
                        index
                        for index, operand in enumerate(inputs)
                        if operand.shape == expected_shape
                    )
                    shape = [{"input": index, "axis": axis} for axis in range(len(expected_shape))]
                (replacement,) = add_kernel(
                    network,
                    plugin_library=plugin,
                    kernel_name=f"kandinsky5.{operation.kernel}_fp32_v1",
                    inputs=inputs,
                    output_specs=[{"dims": shape, "dtype": "float32"}],
                    extra_args=operation.extras,
                )
                tensors[name] = replacement
                for layer, index in consumers[name]:
                    layer.set_input(index, replacement)

    def affine(self, operations, mode):
        biased = set()
        for node in self.nodes:
            if node.op_type == "LayerNormalization":
                epsilon = next((attr.f for attr in node.attribute if attr.name == "epsilon"), 1e-5)
                operations[node.output[0]] = Operation(
                    "layer_norm", tuple(node.input), [{"type": "float", "value": epsilon}]
                )
            if node.op_type == "Gemm":
                attributes = {attr.name: attr for attr in node.attribute}
                if (
                    attributes["alpha"].f != 1
                    or attributes["beta"].f != 1
                    or attributes["transB"].i != 1
                ):
                    raise ValueError(f"Kandinsky 5 has unexpected GEMM attributes at {node.name}")
                operations[node.output[0]] = Operation("linear", tuple(node.input))
            if node.op_type != "Add":
                continue
            for index, name in enumerate(node.input):
                product = self.producers.get(name)
                bias = node.input[1 - index]
                if (
                    product is not None
                    and product.op_type == "MatMul"
                    and product.input[1] in self.initializers
                    and bias.endswith(".bias")
                ):
                    operations[node.output[0]] = Operation(
                        "linear", (*product.input, bias), transpose_weight=True
                    )
                    biased.add(name)
        for node in self.nodes:
            if (
                node.op_type == "MatMul"
                and node.output[0] not in biased
                and node.input[1] in self.initializers
                and (
                    (mode == "text" and ("/mlp/" in node.name or "/o_proj/" in node.name))
                    or (mode == "denoiser" and "/feed_forward/" in node.name)
                )
            ):
                operations[node.output[0]] = Operation(
                    "unbiased_linear", tuple(node.input), transpose_weight=True
                )

    def activation(self, node):
        if node.op_type == "Mul" and any(
            scope in node.name for scope in ("/activation/", "/act_fn/")
        ):
            for name in node.input:
                sigmoid = self.producers.get(name)
                if sigmoid is not None and sigmoid.op_type == "Sigmoid":
                    return Operation(
                        "activation", tuple(sigmoid.input), [{"type": "int", "value": 0}]
                    )
            if node.name.endswith("/feed_forward/activation/Mul_1"):
                division = self.producers[node.name.removesuffix("Mul_1") + "Div_output_0"]
                return Operation("activation", (division.input[0],), [{"type": "int", "value": 1}])
        if node.op_type == "Mul" and node.name.endswith("/activation_fn/Mul_1"):
            return Operation("quick_gelu", (node.input[0],))
        return None


def _output_name(prefix, operation):
    return prefix + operation + "_output_0"


def _attention_output(graph, node):
    if node.op_type != "Transpose" or not node.input:
        return None
    product = graph.producers.get(node.input[0])
    if product is None or product.op_type != "MatMul":
        return None
    if not product.name.endswith(("/attention/MatMul_1", "/self_attn/MatMul_1")) and not any(
        name in product.name for name in ("self_attention/MatMul_1", "cross_attention/MatMul_1")
    ):
        return None
    return product


def _clip_attention(graph, product):
    prefix = product.name.removesuffix("MatMul_1")
    scores = graph.producers[_output_name(prefix, "MatMul")]
    q_scaled, k_scaled = (graph.producers[value] for value in scores.input)
    q_permuted, k_permuted = (graph.producers[scaled.input[0]] for scaled in (q_scaled, k_scaled))
    v_permuted = graph.producers[product.input[1]]
    if (q_permuted.op_type, k_permuted.op_type, v_permuted.op_type) != ("Transpose",) * 3:
        raise ValueError(f"Kandinsky 5 has unexpected CLIP attention at {product.name}")
    return Operation(
        "causal_attention", (q_permuted.input[0], k_permuted.input[0], v_permuted.input[0])
    )


def _qwen_attention(graph, product):
    prefix = product.name.removesuffix("MatMul_1")
    scores = graph.producers[_output_name(prefix, "MatMul")]
    scaled = graph.producers[scores.input[0]]
    rotated = next(
        graph.producers[arg] for arg in scaled.input if graph.producers[arg].op_type == "Add"
    )
    products = [graph.producers[value] for value in rotated.input]
    query = _output_name(prefix, "Transpose")
    q_cos = next(item for item in products if query in item.input)
    q_sin = next(item for item in products if item is not q_cos)
    (cosine,) = (value for value in q_cos.input if value != query)
    (sine,) = (value for value in q_sin.input if graph.producers[value].op_type != "Concat")
    qkv = tuple(_output_name(prefix, op) for op in ("Reshape", "Reshape_1", "Reshape_2"))
    return Operation("qwen_attention", (*qkv, cosine, sine))


def _denoiser_attention(graph, product):
    producers = graph.producers
    probabilities = producers.get(product.input[0])
    if probabilities is None or probabilities.op_type != "Softmax":
        return None
    scores = producers[probabilities.input[0]]
    q_scaled, k_scaled = (producers[name] for name in scores.input)
    q_permuted, k_permuted = (producers[node.input[0]] for node in (q_scaled, k_scaled))
    v_permuted = producers[product.input[1]]
    if (q_permuted.op_type, k_permuted.op_type, v_permuted.op_type) != ("Transpose",) * 3:
        raise ValueError(f"Kandinsky 5 has unexpected denoiser attention at {product.name}")
    return (q_permuted.input[0], k_permuted.input[0], v_permuted.input[0])


def _bind_denoiser_attention(graph):
    import tensorrt as trt

    network = graph.network
    capacity = 512
    regions = {}
    for node in graph.nodes:
        product = _attention_output(graph, node)
        if product is not None:
            args = _denoiser_attention(graph, product)
            if args is not None:
                regions[node.output[0]] = args
    if len(regions) != 102:
        raise ValueError(
            f"Kandinsky 5 expected 102 denoiser attention regions, found {len(regions)}"
        )

    tensors = {network.get_input(i).name: network.get_input(i) for i in range(network.num_inputs)}
    consumers = {result: [] for result in regions}
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            output = layer.get_output(j)
            tensors[output.name] = output
        for j in range(layer.num_inputs):
            operand = layer.get_input(j)
            if operand is not None and operand.name in consumers:
                consumers[operand.name].append((layer, j))

    def constant(value):
        graph.arrays.append(value)
        return network.add_constant(value.shape, value).get_output(0)

    zero = constant(np.array(0.0, dtype=np.float32))
    axis = constant(np.array([1], dtype=np.int32))
    positions = constant(np.arange(capacity, dtype=np.int32).reshape(1, 1, 1, capacity))

    def fixed(tensor):
        if tensor.shape[1] != -1:
            return tensor
        batch, _, heads, width = tensor.shape
        layer = network.add_slice(
            tensor, (0, 0, 0, 0), (batch, capacity, heads, width), (1, 1, 1, 1)
        )
        layer.mode = trt.SampleMode.FILL
        layer.set_input(4, zero)
        return layer.get_output(0)

    plugin = _register_precision()
    for result, names in regions.items():
        query, key, value = (tensors[name] for name in names)
        args = [fixed(query), fixed(key), fixed(value)]
        kernel = "attention"
        if key.shape[1] == -1:
            key_shape = network.add_shape(key).get_output(0)
            length = network.add_gather(key_shape, axis, 0).get_output(0)
            length = network.add_cast(length, trt.int32).get_output(0)
            broadcast = network.add_shuffle(length)
            broadcast.reshape_dims = (1, 1, 1, 1)
            valid = network.add_elementwise(
                positions, broadcast.get_output(0), trt.ElementWiseOperation.LESS
            ).get_output(0)
            args.append(network.add_cast(valid, trt.int32).get_output(0))
            kernel = "masked_attention"
        (replacement,) = add_kernel(
            network,
            plugin_library=plugin,
            kernel_name=f"kandinsky5.{kernel}_fp32_v1",
            inputs=args,
            output_specs=[{"dims": "same_as_input_0", "dtype": "float32"}],
        )
        if query.shape[1] == -1:
            crop = network.add_slice(
                replacement, (0, 0, 0, 0), tuple(replacement.shape), (1, 1, 1, 1)
            )
            crop.set_input(2, network.add_shape(query).get_output(0))
            replacement = crop.get_output(0)
        for layer, index in consumers[result]:
            layer.set_input(index, replacement)


def bind_precision(network, path, mode):
    """Bind source-accurate operations and retain TensorRT's constant storage."""
    graph = _GraphBindings(network, path)
    if mode == "denoiser":
        _bind_denoiser_attention(graph)
    operations = {}
    graph.affine(operations, mode)
    for node in graph.nodes:
        result = node.output[0]
        operation = graph.activation(node)
        if operation is not None:
            operations[result] = operation
        product = _attention_output(graph, node)
        if mode == "clip" and product is not None:
            operations[result] = _clip_attention(graph, product)
        if mode == "text":
            if product is not None:
                operations[result] = _qwen_attention(graph, product)
            if node.op_type == "Mul" and any(value.endswith("norm.weight") for value in node.input):
                prefix = node.name.rsplit("/", 1)[0] + "/"
                (weight,) = (value for value in node.input if value.endswith("norm.weight"))
                source = graph.producers[_output_name(prefix, "Cast")].input[0]
                epsilon = graph.constant(_output_name(prefix, "Constant_1")).item()
                operations[result] = Operation(
                    "qwen_rms", (source, weight), [{"type": "float", "value": epsilon}]
                )
        if mode == "denoiser":
            if node.op_type == "Mul" and node.input[1].endswith(
                (".query_norm.weight", ".key_norm.weight")
            ):
                normalized = graph.producers[node.input[0]]
                operations[result] = Operation("rms_norm", (normalized.input[0], node.input[1]))
            if node.op_type == "Add":
                prefix = node.name.rsplit("/", 1)[0]
                scope = prefix.rsplit("/", 1)[-1]
                if not (
                    scope.startswith(("text_transformer_blocks.", "visual_transformer_blocks."))
                    or scope == "out_layer"
                ):
                    continue
                products = [graph.producers.get(value) for value in node.input]
                mul = next(
                    (item for item in products if item is not None and item.op_type == "Mul"), None
                )
                if mul is not None:
                    (addend,) = (value for value in node.input if value != mul.output[0])
                    operations[result] = Operation("separate_mul_add", (*mul.input, addend))
    graph.apply(operations)
    return graph.arrays
