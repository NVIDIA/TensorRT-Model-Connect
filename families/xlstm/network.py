# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the one-token xLSTM graph and explicit per-layer recurrence.

Norms, gates, the recurrence and the residual stream always run in FP32. ``precision``
sets the type of the projection GEMMs: FP32, or bf16 inputs and weights with the result
cast back to FP32. With ``input_scales`` the listed projection inputs and their weights
run as FP8 GEMMs (see ``quantization.py``); ``observe`` adds one output per quantizable
projection input that reports its largest absolute value, for calibration.
"""

from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt


class Checkpoint:
    def __init__(self, stack, directory):
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            self.mapping = json.loads(index.read_text())["weight_map"]
            names = sorted(set(self.mapping.values()))
            if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
                raise ValueError("xlstm weight index must name local safetensors shards")
        else:
            names = ["model.safetensors"]
            self.mapping = None
        self.shards = {
            name: stack.enter_context(safe_open(directory / name, framework="numpy"))
            for name in names
        }

    def get(self, key, shape):
        shard = self.mapping[key] if self.mapping is not None else "model.safetensors"
        tensor = self.shards[shard].get_tensor(key)
        if tensor.shape != shape or tensor.dtype != np.float32:
            raise ValueError(
                f"xlstm {key}: expected FP32 {shape}, got {tensor.dtype} {tensor.shape}"
            )
        return tensor


GEMM_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}
AMAX_PREFIX = "amax:"


class Graph:
    def __init__(
        self, network, checkpoint=None, *, precision="fp32", input_scales=None, observe=False
    ):
        self.network = network
        self.checkpoint = checkpoint
        self.constants = []
        self.gemm_type = GEMM_TYPES[precision]
        self.input_scales = input_scales or {}
        self.observe = observe
        self.inputs = {}

    def constant(self, value, shape):
        weights = np.ascontiguousarray(value, dtype=np.float32).reshape(shape)
        self.constants.append(weights)
        return self.network.add_constant(shape, weights).get_output(0)

    def weight(self, key, shape, view=None):
        return self.constant(self.checkpoint.get(key, shape), shape if view is None else view)

    def reshape(self, x, shape):
        layer = self.network.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def combine(self, lhs, rhs, op):
        if isinstance(rhs, (float, int)):
            rhs = self.constant(rhs, (1,) * len(lhs.shape))
        return self.network.add_elementwise(
            lhs, rhs, getattr(trt.ElementWiseOperation, op)
        ).get_output(0)

    def unary(self, x, op):
        return self.network.add_unary(x, getattr(trt.UnaryOperation, op)).get_output(0)

    def activate(self, x, op):
        layer = self.network.add_activation(x, getattr(trt.ActivationType, op))
        if op == "SOFTPLUS":
            layer.alpha = 1.0
            layer.beta = 1.0
        return layer.get_output(0)

    def matmul(self, lhs, rhs, transpose=False):
        identity = trt.MatrixOperation.NONE
        right = trt.MatrixOperation.TRANSPOSE if transpose else identity
        return self.network.add_matrix_multiply(lhs, identity, rhs, right).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def gemm_weight(self, key, shape):
        if self.gemm_type == trt.float32:
            return self.weight(key, shape)
        import torch

        value = torch.from_numpy(np.ascontiguousarray(self.checkpoint.get(key, shape)))
        value = value.to(torch.bfloat16).contiguous()
        self.constants.append(value)
        weights = trt.Weights(trt.bfloat16, value.data_ptr(), value.numel())
        return self.network.add_constant(shape, weights).get_output(0)

    def gemm_input(self, x, name):
        """The GEMM operand of input ``name``; projections that share an input share it."""
        if name is None:
            return self.cast(x, self.gemm_type)
        if name not in self.inputs:
            if self.observe:
                peak = self.network.add_reduce(
                    self.unary(x, "ABS"), trt.ReduceOperation.MAX, (1 << len(x.shape)) - 1, True
                ).get_output(0)
                peak.name = AMAX_PREFIX + name
                self.network.mark_output(peak)
            scale = self.input_scales.get(name)
            if scale is None:
                self.inputs[name] = self.cast(x, self.gemm_type)
            else:
                from .quantization import quantize_input

                self.inputs[name] = quantize_input(self, x, scale)
        return self.inputs[name]

    def linear(self, x, prefix, rows, bias=False, *, input_name=None):
        shape = (rows, x.shape[-1])
        if bias:
            # The tiny gate projections stay in FP32.
            w = self.weight(prefix + ".weight", shape)
            y = self.matmul(x, w, transpose=True)
        elif input_name in self.input_scales:
            from .quantization import quantized_weight

            y = self.matmul(
                self.gemm_input(x, input_name),
                quantized_weight(self, prefix + ".weight", shape),
                transpose=True,
            )
        else:
            w = self.gemm_weight(prefix + ".weight", shape)
            y = self.matmul(self.gemm_input(x, input_name), w, transpose=True)
        y = self.cast(y, trt.float32)
        if bias:
            y = self.combine(y, self.weight(prefix + ".bias", (rows,), (1, rows)), "SUM")
        return y

    def average(self, x):
        return self.network.add_reduce(
            x, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)

    def normalize(self, x, eps, *, centered=False):
        if centered:
            x = self.combine(x, self.average(x), "SUB")
        mean_square = self.average(self.combine(x, x, "PROD"))
        inverse = self.unary(self.unary(self.combine(mean_square, eps, "SUM"), "SQRT"), "RECIP")
        return self.combine(x, inverse, "PROD")

    def rms_weighted(self, x, weight, eps):
        w = self.weight(weight, (x.shape[-1],), (1, x.shape[-1]))
        return self.combine(self.normalize(x, eps), w, "PROD")

    def soft_cap(self, x, cap):
        return self.combine(self.activate(self.combine(x, cap, "DIV"), "TANH"), cap, "PROD")

    def recurrence(self, q, k, v, i, f, c, n, m, *, query_head, eps):
        # C is a matrix memory. N and M track the denominator and log scale.
        log_f = self.unary(self.activate(self.unary(f, "NEG"), "SOFTPLUS"), "NEG")
        retained_log_scale = self.combine(log_f, m, "SUM")
        next_m = self.combine(retained_log_scale, i, "MAX")
        keep = self.unary(self.combine(retained_log_scale, next_m, "SUB"), "EXP")
        write = self.unary(self.combine(i, next_m, "SUB"), "EXP")
        next_c = self.combine(
            self.combine(keep, c, "PROD"),
            self.combine(write, self.matmul(k, v), "PROD"),
            "SUM",
        )
        next_n = self.combine(self.combine(keep, n, "PROD"), self.combine(write, k, "PROD"), "SUM")
        q = self.combine(q, 1.0 / math.sqrt(query_head), "PROD")
        floor = self.unary(self.unary(next_m, "NEG"), "EXP")
        denom = self.combine(self.unary(self.matmul(q, next_n), "ABS"), floor, "MAX")
        h = self.combine(self.matmul(q, next_c), self.combine(denom, eps, "SUM"), "DIV")
        return h, (next_c, next_n, next_m)

    def mlstm(self, x, weights, config, state):
        heads, qdim, vdim = config.heads, config.query_head, config.value_head
        name = weights + ".in"
        q = self.linear(x, weights + ".q", heads * qdim, input_name=name)
        k = self.linear(x, weights + ".k", heads * qdim, input_name=name)
        v = self.linear(x, weights + ".v", heads * vdim, input_name=name)
        q = self.reshape(q, (heads, 1, qdim))
        k = self.reshape(k, (heads, qdim, 1))
        v = self.reshape(v, (heads, 1, vdim))
        i = self.linear(x, weights + ".igate_preact", heads, bias=True)
        f = self.linear(x, weights + ".fgate_preact", heads, bias=True)
        i = self.reshape(self.soft_cap(i, config.gate_cap), (heads, 1, 1))
        f = self.reshape(self.soft_cap(f, config.gate_cap), (heads, 1, 1))
        h, present = self.recurrence(q, k, v, i, f, *state, query_head=qdim, eps=config.cell_eps)
        norm = self.reshape(self.normalize(h, config.norm_eps, centered=True), (1, heads * vdim))
        norm_weight = self.weight(
            weights + ".multihead_norm.weight", (heads * vdim,), (1, heads * vdim)
        )
        norm = self.combine(norm, norm_weight, "PROD")
        gate = self.linear(x, weights + ".ogate_preact", heads * vdim, input_name=name)
        gate = self.activate(gate, "SIGMOID")
        return self.linear(
            self.combine(norm, gate, "PROD"),
            weights + ".out_proj",
            config.hidden,
            input_name=weights + ".out_proj",
        ), present

    def block(self, x, layer, config):
        weights = f"backbone.blocks.{layer}"
        kinds = ("c", "n", "m")
        state = tuple(
            self.network.add_input(f"{kind}_{layer}", trt.float32, shape)
            for kind, shape in zip(kinds, config.state_shapes, strict=True)
        )
        norm = self.rms_weighted(x, weights + ".norm_mlstm.weight", config.norm_eps)
        update, present = self.mlstm(norm, weights + ".mlstm_layer", config, state)
        for kind, value in zip(kinds, present, strict=True):
            value.name = f"present_{kind}_{layer}"
            self.network.mark_output(value)

        residual = self.combine(x, update, "SUM")
        norm = self.rms_weighted(residual, weights + ".norm_ffn.weight", config.norm_eps)
        name = weights + ".ffn.in"
        gate = self.linear(
            norm, weights + ".ffn.proj_up_gate", config.intermediate, input_name=name
        )
        silu = self.combine(gate, self.activate(gate, "SIGMOID"), "PROD")
        up = self.linear(norm, weights + ".ffn.proj_up", config.intermediate, input_name=name)
        down = self.linear(
            self.combine(up, silu, "PROD"),
            weights + ".ffn.proj_down",
            config.hidden,
            input_name=weights + ".ffn.proj_down",
        )
        return self.combine(residual, down, "SUM")


# Projection inputs of one block that can be quantized: the mLSTM input (q, k, v and
# output gate), the mLSTM output projection, the FFN input (proj_up_gate and proj_up)
# and the FFN down projection.
INPUT_KINDS = ("mlstm_layer.in", "mlstm_layer.out_proj", "ffn.in", "ffn.proj_down")


def input_names(config):
    """Every projection input that can be quantized, in graph order."""
    return tuple(
        f"backbone.blocks.{layer}.{kind}" for layer in range(config.layers) for kind in INPUT_KINDS
    )


def build_plan(directory, config, verbose, *, precision="fp32", input_scales=None, observe=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 1024**3)
    with ExitStack() as stack:
        graph = Graph(
            network,
            Checkpoint(stack, directory),
            precision=precision,
            input_scales=input_scales,
            observe=observe,
        )
        token = network.add_input("token_id", trt.int32, (1,))
        shape = (config.vocab, config.hidden)
        table = graph.gemm_weight("backbone.embeddings.weight", shape)
        x = graph.cast(network.add_gather(table, token, 0).get_output(0), trt.float32)
        for layer in range(config.layers):
            x = graph.block(x, layer, config)
        x = graph.rms_weighted(x, "backbone.out_norm.weight", config.norm_eps)
        logits = graph.soft_cap(graph.linear(x, "lm_head", config.vocab), config.logit_cap)
        logits.name = "logits"
        network.mark_output(logits)
        plan = builder.build_serialized_network(network, settings)
        if plan is None:
            raise RuntimeError("TensorRT failed to build the xlstm recurrent network")
        return memoryview(plan)
