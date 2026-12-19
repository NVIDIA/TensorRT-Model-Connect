# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the FP32 rounding boundaries used by the published Echo model."""

import json

import torch
from torch.nn import functional as F


def export_kernel(graph, name, inputs, *, dims="same_as_input_0", workspace=0, extra=None):
    spec = {
        "num_inputs": len(inputs),
        "num_outputs": 1,
        "workspace_bytes": workspace,
        "outputs": [{"dims": dims, "dtype": "float32"}],
    }
    if extra is not None:
        spec["extra_args"] = [{"type": "float", "value": extra}]
    return graph.op(
        "trtmc::TvmFfiKernel",
        *inputs,
        plugin_version_s="2",
        kernel_name_s=f"joy_echo.{name}_fp32_v1",
        shape_spec_s=json.dumps(spec, separators=(",", ":")),
    )


def _linear(graph, name, inputs, rank, width):
    features = inputs[0]
    shape = features.type().sizes() or [None] * rank
    dims = [{"input": 0, "axis": axis} for axis in range(rank - 1)] + [width]
    return export_kernel(graph, name, inputs, dims=dims, workspace=32 << 20).setType(
        features.type().with_sizes([*shape[:-1], width])
    )


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, bias, rank, width):
        return F.linear(features, weight, bias)

    @staticmethod
    def symbolic(graph, features, weight, bias, rank, width):
        return _linear(graph, "linear", (features, weight, bias), rank, width)


class _BiaslessLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, rank, width):
        return F.linear(features, weight)

    @staticmethod
    def symbolic(graph, features, weight, rank, width):
        return _linear(graph, "linear_biasless", (features, weight), rank, width)


class Linear(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.width = original.out_features

    def forward(self, features):
        if self.bias is None:
            return _BiaslessLinear.apply(features, self.weight, features.ndim, self.width)
        return _Linear.apply(features, self.weight, self.bias, features.ndim, self.width)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, scale):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scale)

    @staticmethod
    def symbolic(graph, query, key, value, mask, scale):
        shape = query.type().sizes() or [None] * 4
        order = [0, 2, 1, 3]
        layout = export_kernel(
            graph,
            "attention",
            (query, key, value, mask),
            dims=[{"input": 0, "axis": axis} for axis in order],
            extra=scale,
        ).setType(query.type().with_sizes([shape[axis] for axis in order]))
        return graph.op("Transpose", layout, perm_i=order).setType(query.type())


def attention(query, key, value, mask, scale=None):
    if mask is None:
        mask = query.new_zeros((1, 1, 1, 1))
    if scale is None:
        scale = float(query.shape[-1]) ** -0.5
    return _Attention.apply(query, key, value, mask, scale)


def gemma_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.models.gemma3.modeling_gemma3 import repeat_kv

    if attention_mask is None or dropout:
        raise ValueError("Joy Echo Gemma requires its fixed additive mask and inference mode")
    groups = module.num_key_value_groups
    result = attention(
        query, repeat_kv(key, groups), repeat_kv(value, groups), attention_mask, scaling
    )
    return result.transpose(1, 2).contiguous(), None


class _Gelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features):
        return F.gelu(features, approximate="tanh")

    @staticmethod
    def symbolic(graph, features):
        return export_kernel(graph, "gelu", (features,)).setType(features.type())


class Gelu(torch.nn.Module):
    def forward(self, features):
        return _Gelu.apply(features)


class ProjectedGelu(Gelu):
    def __init__(self, original):
        super().__init__()
        self.proj = Linear(original.proj)

    def forward(self, features):
        return super().forward(self.proj(features))


class _GemmaNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, epsilon):
        return (
            features
            * torch.rsqrt(features.square().mean(-1, keepdim=True) + epsilon)
            * (1 + weight)
        )

    @staticmethod
    def symbolic(graph, features, weight, epsilon):
        return export_kernel(graph, "gemma_norm", (features, weight), extra=epsilon).setType(
            features.type()
        )


class GemmaNorm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps

    def forward(self, features):
        return _GemmaNorm.apply(features, self.weight, self.epsilon)


class FeatureNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features):
        return features * torch.rsqrt(features.square().mean(2, keepdim=True) + 1e-6)

    @staticmethod
    def symbolic(graph, features):
        return export_kernel(graph, "feature_norm", (features,)).setType(features.type())


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, epsilon):
        return F.layer_norm(features, (features.shape[-1],), eps=epsilon)

    @staticmethod
    def symbolic(graph, features, epsilon):
        return export_kernel(graph, "layer_norm", (features,), extra=epsilon).setType(
            features.type()
        )


class LayerNorm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.elementwise_affine:
            raise ValueError("Joy Echo output normalization is non-affine")
        self.epsilon = original.eps

    def forward(self, features):
        return _LayerNorm.apply(features, self.epsilon)


def lower_projections(module):
    from diffusers.models.activations import GELU as DiffusersGelu

    for name, child in module.named_children():
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, Linear(child))
        elif isinstance(child, DiffusersGelu) and child.approximate == "tanh":
            setattr(module, name, ProjectedGelu(child))
        else:
            lower_projections(child)


def preserve_pointwise_rounding(path, dimensions):
    """Keep TensorRT fusion from contracting the reference's separate FP32 operations."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    operations = {"Add": 0, "Sub": 1, "Mul": 2, "Sigmoid": 3}
    nodes = list(model.graph.node)
    del model.graph.node[:]
    for node in nodes:
        shape = dimensions.get(node.output[0]) if node.output else None
        if node.domain or node.op_type not in operations or not shape or any(d <= 0 for d in shape):
            model.graph.node.append(node)
            continue
        inputs = list(node.input)
        if node.op_type == "Sigmoid":
            inputs *= 2
        spec = {
            "num_inputs": 2,
            "num_outputs": 1,
            "workspace_bytes": 0,
            "outputs": [{"dims": shape, "dtype": "float32"}],
            "extra_args": [{"type": "int", "value": operations[node.op_type]}],
        }
        model.graph.node.append(
            onnx.helper.make_node(
                "TvmFfiKernel",
                inputs,
                list(node.output),
                name=node.name,
                domain="trtmc",
                plugin_version="2",
                kernel_name="joy_echo.pointwise_fp32_v1",
                shape_spec=json.dumps(spec, separators=(",", ":")),
            )
        )
    onnx.save(model, path)
