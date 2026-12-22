# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for timm-backed Conditional DETR.

The ResNet-50 backbone, the input projection and the encoder run in the work precision
(fp16 or fp32). The decoder, the class and box heads and the inverse-sigmoid box update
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
            raise ValueError(
                f"Conditional DETR work dtype must be float16 or float32, got {work_dtype}"
            )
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
            raise ValueError(f"Invalid Conditional DETR FP32 tensor {name}; expected shape {shape}")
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

    def sine_embedding(self, coordinates, half_hidden):
        indices = np.arange(half_hidden)
        frequencies = 10000 ** (2 * (indices // 2) / half_hidden)
        broadcast = (1,) * len(coordinates[0].shape) + (half_hidden,)
        scales = self.constant(np.full((1,) * len(broadcast), 2 * np.pi))
        divisor = self.constant(frequencies.reshape(broadcast))
        even = self.constant((indices % 2 == 0).reshape(broadcast), np.bool_)
        features = []
        for coord in coordinates:
            radians = self.elt(self.reshape(coord, (0,) * len(coord.shape) + (1,)), scales, E.PROD)
            angles = self.elt(radians, divisor, E.DIV)
            features.append(
                self.network.add_select(
                    even, self.unary(angles, U.SIN), self.unary(angles, U.COS)
                ).get_output(0)
            )
        return self.concat(features, len(coordinates[0].shape))

    def spatial_position(self, features, hidden):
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
        return self.reshape(self.sine_embedding(coordinates, hidden // 2), (-1, hidden))

    def heads(self, tensor, heads):
        return self.reshape(tensor, (-1, heads, tensor.shape[-1] // heads))

    def attention(self, query, key, value, output_name, hidden):
        # Explicit FP32 QK, softmax and AV also support differing Q/K and V widths.
        query = self.reshape(query, (0, 0, 0), (1, 0, 2))
        key = self.reshape(key, (0, 0, 0), (1, 0, 2))
        value = self.reshape(value, (0, 0, 0), (1, 0, 2))
        scale = self.constant([[[query.shape[-1] ** -0.5]]])
        scores = self.network.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        softmax = self.network.add_softmax(self.elt(scores, scale, E.PROD))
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
        intermediate = self.activation(
            self.linear(tensor, f"{prefix}.fc1", expanded), trt.ActivationType.RELU
        )
        update = self.linear(intermediate, f"{prefix}.fc2", hidden)
        return self.norm(self.elt(tensor, update, E.SUM), f"{prefix}.final_layer_norm")

    def encode(self, rows, position, cfg):
        for index in range(cfg.encoder_layers):
            layer = f"model.encoder.layers.{index}"
            attention = f"{layer}.self_attn"
            with_position = self.elt(rows, position, E.SUM)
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

    def decode(self, memory, position, cfg):
        hidden = cfg.hidden
        queries = self.constant(np.zeros((cfg.num_queries, hidden), dtype=np.float32))
        query_pos = self.constant(
            self.weight("model.query_position_embeddings.weight", (cfg.num_queries, hidden))
        )
        logits = self.mlp(query_pos, "model.decoder.ref_point_head", (hidden, 2))
        centers = self.activation(logits, trt.ActivationType.SIGMOID)
        center_yx = [
            self.network.add_slice(centers, (0, axis), (cfg.num_queries, 1), (1, 1)).get_output(0)
            for axis in (1, 0)
        ]
        coordinate_rows = [self.reshape(coord, (cfg.num_queries,)) for coord in center_yx]
        ref_sine = self.sine_embedding(coordinate_rows, hidden // 2)

        for index in range(cfg.decoder_layers):
            layer = f"model.decoder.layers.{index}"
            query_sine = ref_sine
            if index:
                scale = self.mlp(queries, "model.decoder.query_scale", (hidden, hidden))
                query_sine = self.elt(ref_sine, scale, E.PROD)
            q = self.elt(
                self.linear(queries, f"{layer}.sa_qcontent_proj", hidden),
                self.linear(query_pos, f"{layer}.sa_qpos_proj", hidden),
                E.SUM,
            )
            k = self.elt(
                self.linear(queries, f"{layer}.sa_kcontent_proj", hidden),
                self.linear(query_pos, f"{layer}.sa_kpos_proj", hidden),
                E.SUM,
            )
            v = self.linear(queries, f"{layer}.sa_v_proj", hidden)
            update = self.attention(
                *(self.heads(x, cfg.decoder_heads) for x in (q, k, v)),
                f"{layer}.self_attn.out_proj",
                hidden,
            )
            queries = self.norm(self.elt(queries, update, E.SUM), f"{layer}.self_attn_layer_norm")

            q = self.linear(queries, f"{layer}.ca_qcontent_proj", hidden)
            k = self.linear(memory, f"{layer}.ca_kcontent_proj", hidden)
            key_pos = self.linear(position, f"{layer}.ca_kpos_proj", hidden)
            if index == 0:
                q = self.elt(q, self.linear(query_pos, f"{layer}.ca_qpos_proj", hidden), E.SUM)
                k = self.elt(k, key_pos, E.SUM)
            query_sine = self.linear(query_sine, f"{layer}.ca_qpos_sine_proj", hidden)
            q = self.concat([self.heads(x, cfg.decoder_heads) for x in (q, query_sine)], 2)
            k = self.concat([self.heads(x, cfg.decoder_heads) for x in (k, key_pos)], 2)
            v = self.heads(self.linear(memory, f"{layer}.ca_v_proj", hidden), cfg.decoder_heads)
            update = self.attention(q, k, v, f"{layer}.encoder_attn.out_proj", hidden)
            queries = self.norm(
                self.elt(queries, update, E.SUM), f"{layer}.encoder_attn_layer_norm"
            )
            queries = self.ffn(queries, layer, hidden, cfg.decoder_ffn)

        return self.norm(queries, "model.decoder.layernorm"), centers

    def outputs(self, pixels, cfg):
        work = self.work_dtype
        self.dtype = work
        feature_map = self.backbone(self.cast(pixels, work), cfg.hidden)
        rows = self.reshape(feature_map, (-1, cfg.hidden), (0, 2, 3, 1))
        self.dtype = FP32
        position = self.spatial_position(feature_map, cfg.hidden)
        self.dtype = work
        memory = self.encode(rows, self.cast(position, work), cfg)
        self.dtype = FP32
        queries, centers = self.decode(self.cast(memory, FP32), position, cfg)
        logits = self.linear(queries, "class_labels_classifier", cfg.num_classes)
        boxes = self.mlp(queries, "bbox_predictor", (cfg.hidden, cfg.hidden, 4))
        epsilon = self.constant([[1e-5]])
        center = self.elt(centers, epsilon, E.MAX)
        complement = self.elt(self.constant([[1.0]]), centers, E.SUB)
        complement = self.elt(complement, epsilon, E.MAX)
        inverse = self.unary(self.elt(center, complement, E.DIV), U.LOG)
        zeros = self.constant(np.zeros((cfg.num_queries, 2), dtype=np.float32))
        boxes = self.elt(boxes, self.concat([inverse, zeros], 1), E.SUM)
        boxes = self.activation(boxes, trt.ActivationType.SIGMOID)
        return (
            self.reshape(logits, (1, cfg.num_queries, cfg.num_classes)),
            self.reshape(boxes, (1, cfg.num_queries, 4)),
        )
