# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for timm-backed DAB-DETR.

The ResNet-50 backbone, the input projection and the encoder run in the work precision
(fp16 or fp32). The decoder with its anchor boxes, the box refinement and the class head
always run in float32: a decoder built in fp16 gives wrong detections (see the README). The
engine input and outputs are float32 in both precisions.
"""

import numpy as np
import tensorrt as trt

from .weights import BACKBONE, RESNET50, batch_norm_affine

E = trt.ElementWiseOperation
U = trt.UnaryOperation
FP32 = np.dtype(np.float32)


class Graph:
    def __init__(self, network, weights, work_dtype=np.float32, quant_ctx=None):
        self.network = network
        self.weights = weights
        # FP8 Q/DQ routing of the recipe projections (quantization.QuantContext), or None.
        self.quant_ctx = quant_ctx
        self.work_dtype = np.dtype(work_dtype)
        if self.work_dtype not in (np.dtype(np.float16), FP32):
            raise ValueError(f"DAB-DETR work dtype must be float16 or float32, got {work_dtype}")
        # Float constants and weights take this dtype; outputs() switches it per region.
        self.dtype = FP32

    def constant(self, data, dtype=None):
        array = np.asarray(data, dtype=self.dtype if dtype is None else dtype, order="C")
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, tensor, dtype):
        target = trt.float16 if np.dtype(dtype) == np.float16 else trt.float32
        if tensor.dtype == target:
            return tensor
        return self.network.add_cast(tensor, target).get_output(0)

    def elt(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def unary(self, tensor, op):
        return self.network.add_unary(tensor, op).get_output(0)

    def activation(self, tensor, op):
        return self.network.add_activation(tensor, op).get_output(0)

    def reshape(self, tensor, shape, permutation=None):
        layer = self.network.add_shuffle(tensor)
        if permutation is not None:
            layer.first_transpose = trt.Permutation(permutation)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def concat(self, inputs, axis):
        layer = self.network.add_concatenation(inputs)
        layer.axis = axis
        return layer.get_output(0)

    def weight(self, name, shape):
        value = self.weights[name]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid DAB-DETR FP32 tensor {name}; expected shape {shape}")
        return value

    def linear(self, tensor, name, width):
        weight = self.weight(f"{name}.weight", (width, tensor.shape[-1]))
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(name):
            activation = self.quant_ctx.quantize_input(self.network, tensor, name)
            product = self.quant_ctx.matmul(self.network, activation, name)
        else:
            product = self.network.add_matrix_multiply(
                tensor,
                trt.MatrixOperation.NONE,
                self.constant(weight),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        return self.elt(product, self.constant(self.weight(f"{name}.bias", (width,))[None]), E.SUM)

    def norm(self, tensor, name):
        width = tensor.shape[-1]
        scale = self.constant(self.weight(f"{name}.weight", (width,))[None])
        bias = self.constant(self.weight(f"{name}.bias", (width,))[None])
        layer = self.network.add_normalization_v2(tensor, scale, bias, 1 << 1)
        layer.epsilon = 1e-5
        if tensor.dtype == trt.float16 and hasattr(layer, "compute_precision"):
            layer.compute_precision = trt.float32
        return layer.get_output(0)

    def conv(self, tensor, name, width, kernel, stride=1, padding=0, batch_norm=None):
        weight = self.weight(f"{name}.weight", (width, tensor.shape[1], kernel, kernel))
        bias = (
            self.weight(f"{name}.bias", (width,))
            if batch_norm is None
            else np.zeros(width, dtype=np.float32)
        )
        layer = self.network.add_convolution_nd(
            tensor, width, (kernel, kernel), weight.astype(self.dtype), bias.astype(self.dtype)
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        output = layer.get_output(0)
        if batch_norm is None:
            return output
        gamma = self.weight(f"{batch_norm}.weight", (width,))
        beta = self.weight(f"{batch_norm}.bias", (width,))
        mean = self.weight(f"{batch_norm}.running_mean", (width,))
        variance = self.weight(f"{batch_norm}.running_var", (width,))
        scale, shift = batch_norm_affine(gamma, beta, mean, variance)
        output = self.elt(output, self.constant(scale[None, :, None, None]), E.PROD)
        return self.elt(output, self.constant(shift[None, :, None, None]), E.SUM)

    def backbone(self, pixels, hidden):
        relu = trt.ActivationType.RELU
        x = self.conv(pixels, f"{BACKBONE}.conv1", 64, 7, 2, 3, f"{BACKBONE}.bn1")
        pool = self.network.add_pooling_nd(self.activation(x, relu), trt.PoolingType.MAX, (3, 3))
        pool.stride_nd = (2, 2)
        pool.padding_nd = (1, 1)
        x = pool.get_output(0)
        for stage, (blocks, width, output) in enumerate(RESNET50, start=1):
            for block in range(blocks):
                name = f"{BACKBONE}.layer{stage}.{block}"
                stride = 2 if stage > 1 and block == 0 else 1
                skip = x
                if block == 0:
                    skip = self.conv(
                        x,
                        f"{name}.downsample.0",
                        output,
                        1,
                        stride,
                        batch_norm=f"{name}.downsample.1",
                    )
                x = self.conv(x, f"{name}.conv1", width, 1, batch_norm=f"{name}.bn1")
                x = self.conv(
                    self.activation(x, relu), f"{name}.conv2", width, 3, stride, 1, f"{name}.bn2"
                )
                x = self.conv(
                    self.activation(x, relu), f"{name}.conv3", output, 1, batch_norm=f"{name}.bn3"
                )
                x = self.activation(self.elt(x, skip, E.SUM), relu)
        return self.conv(x, "model.input_projection", hidden, 1)

    def sine_embedding(self, coordinates, half_hidden, temperatures, scale=2 * np.pi):
        indices = np.arange(half_hidden)
        broadcast = (1,) * len(coordinates[0].shape) + (half_hidden,)
        scales = self.constant(np.full((1,) * len(broadcast), scale))
        even = self.constant((indices % 2 == 0).reshape(broadcast), np.bool_)
        features = []
        for coord, temperature in zip(coordinates, temperatures, strict=True):
            frequencies = temperature ** (2 * (indices // 2) / half_hidden)
            divisor = self.constant(frequencies.reshape(broadcast))
            radians = self.elt(self.reshape(coord, (0,) * len(coord.shape) + (1,)), scales, E.PROD)
            angles = self.elt(radians, divisor, E.DIV)
            features.append(
                self.network.add_select(
                    even, self.unary(angles, U.SIN), self.unary(angles, U.COS)
                ).get_output(0)
            )
        return self.concat(features, len(coordinates[0].shape))

    def spatial_position(self, features, cfg):
        shape = self.network.add_shape(features).get_output(0)
        spatial = self.network.add_slice(shape, (2,), (2,), (1,)).get_output(0)
        coordinates = []
        for axis, steps in enumerate(([1.0, 0.0], [0.0, 1.0])):
            grid = self.network.add_fill((1, 1), trt.FillOperation.LINSPACE, trt.float32)
            grid.set_input(0, spatial)
            grid.set_input(1, self.constant(1.0))
            grid.set_input(2, self.constant(steps))
            length = self.network.add_slice(spatial, (axis,), (1,), (1,)).get_output(0)
            length = self.network.add_cast(length, trt.float32).get_output(0)
            denominator = self.elt(self.reshape(length, (1, 1)), self.constant([[1e-6]]), E.SUM)
            coordinates.append(self.elt(grid.get_output(0), denominator, E.DIV))
        position = self.sine_embedding(
            coordinates,
            cfg.hidden // 2,
            (cfg.temperature_height, cfg.temperature_width),
            cfg.position_scale,
        )
        return self.reshape(position, (-1, cfg.hidden))

    def heads(self, tensor, heads):
        return self.reshape(tensor, (-1, heads, tensor.shape[-1] // heads))

    def attention(self, query, key, value, output_name, hidden):
        # Explicit FP32 QK, softmax and AV also support differing Q/K and V widths.
        query = self.reshape(query, (0, 0, 0), (1, 0, 2))
        key = self.reshape(key, (0, 0, 0), (1, 0, 2))
        value = self.reshape(value, (0, 0, 0), (1, 0, 2))
        scale = self.constant([[[query.shape[-1] ** -0.5]]])
        query = self.elt(query, scale, E.PROD)
        scores = self.network.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        attended = self.network.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
        ).get_output(0)
        rows = self.reshape(attended, (-1, hidden), (1, 0, 2))
        return self.linear(rows, output_name, hidden)

    def mlp(self, tensor, prefix, widths):
        for index, width in enumerate(widths):
            if index:
                tensor = self.activation(tensor, trt.ActivationType.RELU)
            tensor = self.linear(tensor, f"{prefix}.layers.{index}", width)
        return tensor

    def ffn(self, tensor, prefix, hidden, expanded):
        intermediate = self.linear(tensor, f"{prefix}.fc1", expanded)
        slope = self.constant(self.weight(f"{prefix}.activation_fn.weight", (1,))[None])
        intermediate = self.network.add_parametric_relu(intermediate, slope).get_output(0)
        update = self.linear(intermediate, f"{prefix}.fc2", hidden)
        return self.norm(self.elt(tensor, update, E.SUM), f"{prefix}.final_layer_norm")

    def encode(self, rows, position, cfg):
        for index in range(cfg.encoder_layers):
            layer = f"model.encoder.layers.{index}"
            attention = f"{layer}.self_attn"
            scale = self.mlp(rows, "model.encoder.query_scale", (cfg.hidden, cfg.hidden))
            with_position = self.elt(rows, self.elt(position, scale, E.PROD), E.SUM)
            q = self.linear(with_position, f"{attention}.q_proj", cfg.hidden)
            k = self.linear(with_position, f"{attention}.k_proj", cfg.hidden)
            v = self.linear(rows, f"{attention}.v_proj", cfg.hidden)
            update = self.attention(
                *(self.heads(x, cfg.encoder_heads) for x in (q, k, v)),
                f"{attention}.out_proj",
                cfg.hidden,
            )
            rows = self.norm(self.elt(rows, update, E.SUM), f"{layer}.self_attn_layer_norm")
            rows = self.ffn(rows, layer, cfg.hidden, cfg.encoder_ffn)
        return rows

    def columns(self, tensor, start, width):
        return self.network.add_slice(
            tensor, (0, start), (tensor.shape[0], width), (1, 1)
        ).get_output(0)

    def decoder_self_attention(self, queries, query_pos, prefix, cfg):
        hidden = cfg.hidden
        query = self.elt(
            self.linear(queries, f"{prefix}.self_attn_query_content_proj", hidden),
            self.linear(query_pos, f"{prefix}.self_attn_query_pos_proj", hidden),
            E.SUM,
        )
        key = self.elt(
            self.linear(queries, f"{prefix}.self_attn_key_content_proj", hidden),
            self.linear(query_pos, f"{prefix}.self_attn_key_pos_proj", hidden),
            E.SUM,
        )
        value = self.linear(queries, f"{prefix}.self_attn_value_proj", hidden)
        update = self.attention(
            *(self.heads(x, cfg.decoder_heads) for x in (query, key, value)),
            f"{prefix}.self_attn.output_proj",
            hidden,
        )
        return self.norm(self.elt(queries, update, E.SUM), f"{prefix}.self_attn_layer_norm")

    def decoder_cross_attention(self, queries, query_pos, query_sine, memory, position, index, cfg):
        prefix = f"model.decoder.layers.{index}.cross_attn"
        hidden = cfg.hidden
        query = self.linear(queries, f"{prefix}.cross_attn_query_content_proj", hidden)
        key = self.linear(memory, f"{prefix}.cross_attn_key_content_proj", hidden)
        key_pos = self.linear(position, f"{prefix}.cross_attn_key_pos_proj", hidden)
        if index == 0:
            position_proj = self.linear(query_pos, f"{prefix}.cross_attn_query_pos_proj", hidden)
            query = self.elt(query, position_proj, E.SUM)
            key = self.elt(key, key_pos, E.SUM)

        query_sine = self.linear(query_sine, f"{prefix}.cross_attn_query_pos_sine_proj", hidden)
        query = self.concat([self.heads(x, cfg.decoder_heads) for x in (query, query_sine)], 2)
        key = self.concat([self.heads(x, cfg.decoder_heads) for x in (key, key_pos)], 2)
        value = self.linear(memory, f"{prefix}.cross_attn_value_proj", hidden)
        update = self.attention(
            query,
            key,
            self.heads(value, cfg.decoder_heads),
            f"{prefix}.cross_attn.output_proj",
            hidden,
        )
        return self.norm(self.elt(queries, update, E.SUM), f"{prefix}.cross_attn_layer_norm")

    def refine_boxes(self, queries, anchors, hidden):
        delta = self.mlp(queries, "model.decoder.bbox_embed", (hidden, hidden, 4))
        epsilon = self.constant([[1e-5]])
        numerator = self.elt(anchors, epsilon, E.MAX)
        complement = self.elt(self.constant([[1.0]]), anchors, E.SUB)
        denominator = self.elt(complement, epsilon, E.MAX)
        inverse = self.unary(self.elt(numerator, denominator, E.DIV), U.LOG)
        return self.activation(self.elt(delta, inverse, E.SUM), trt.ActivationType.SIGMOID)

    def query_position(self, queries, anchors, index, cfg):
        hidden = cfg.hidden
        half = hidden // 2
        coordinates = [
            self.reshape(self.columns(anchors, axis, 1), (cfg.num_queries,))
            for axis in (1, 0, 2, 3)
        ]
        sine = self.sine_embedding(coordinates, half, (10000,) * 4)
        query_pos = self.mlp(sine, "model.decoder.ref_point_head", (hidden, hidden))
        query_sine = self.columns(sine, 0, hidden)
        if index:
            scale = self.mlp(queries, "model.decoder.query_scale", (hidden, hidden))
            query_sine = self.elt(query_sine, scale, E.PROD)
        reference_size = self.mlp(queries, "model.decoder.ref_anchor_head", (hidden, 2))
        reference_size = self.activation(reference_size, trt.ActivationType.SIGMOID)
        # The sine tensor encodes y before x, so apply height modulation first.
        modulated = [
            self.elt(
                self.columns(query_sine, start, half),
                self.elt(
                    self.columns(reference_size, size_axis, 1),
                    self.columns(anchors, anchor_axis, 1),
                    E.DIV,
                ),
                E.PROD,
            )
            for start, size_axis, anchor_axis in ((0, 1, 3), (half, 0, 2))
        ]
        return query_pos, self.concat(modulated, 1)

    def outputs(self, pixels, cfg):
        hidden = cfg.hidden
        work = self.work_dtype
        self.dtype = work
        features = self.backbone(self.cast(pixels, work), hidden)
        rows = self.reshape(features, (-1, hidden), (0, 2, 3, 1))
        self.dtype = FP32
        position = self.spatial_position(features, cfg)
        self.dtype = work
        memory = self.encode(rows, self.cast(position, work), cfg)
        self.dtype = FP32
        memory = self.cast(memory, FP32)

        queries = self.constant(np.zeros((cfg.num_queries, hidden), dtype=np.float32))
        anchors = self.weight("model.query_refpoint_embeddings.weight", (cfg.num_queries, 4))
        anchors = self.activation(self.constant(anchors), trt.ActivationType.SIGMOID)
        for index in range(cfg.decoder_layers):
            prefix = f"model.decoder.layers.{index}"
            query_pos, query_sine = self.query_position(queries, anchors, index, cfg)
            queries = self.decoder_self_attention(queries, query_pos, f"{prefix}.self_attn", cfg)
            queries = self.decoder_cross_attention(
                queries, query_pos, query_sine, memory, position, index, cfg
            )
            queries = self.ffn(queries, f"{prefix}.mlp", hidden, cfg.decoder_ffn)
            if index + 1 < cfg.decoder_layers:
                anchors = self.refine_boxes(queries, anchors, hidden)

        queries = self.norm(queries, "model.decoder.layernorm")
        boxes = self.refine_boxes(queries, anchors, hidden)
        logits = self.linear(queries, "class_embed", cfg.num_classes)
        return (
            self.reshape(logits, (1, cfg.num_queries, cfg.num_classes)),
            self.reshape(boxes, (1, cfg.num_queries, 4)),
        )
