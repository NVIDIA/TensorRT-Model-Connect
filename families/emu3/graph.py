# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives (FP32 or bf16 work tensors)."""

import numpy as np
import tensorrt as trt

# Build precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    """Graph helpers. Floating-point constants use the work type of ``precision``; the RMS
    statistics, the attention scores, mask and Softmax and every engine input and output
    stay FP32."""

    def __init__(self, network, weights, precision="fp32", quant=None):
        self.n = network
        self.w = weights
        self.storage = []
        self.work = WORK_TYPES[precision]
        # Quantized projections of the text decoder (``quantization.QuantContext``) or None.
        self.quant = quant

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"Emu3 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Emu3 checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        """A constant; FP32 values become work-type constants unless ``dtype`` is ``None``
        (always FP32)."""
        if dtype is None:
            dtype = np.float32
        elif dtype is np.float32 and self.work == trt.bfloat16:
            import ml_dtypes

            value = np.asarray(value, dtype=np.float32)
            if not value.ndim:
                value = value.reshape(1)
            array = np.ascontiguousarray(value.astype(ml_dtypes.bfloat16))
            self.storage.append(array)
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            return self.n.add_constant(array.shape, weights).get_output(0)
        value = np.asarray(value, dtype=dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            dtype = None if x.dtype == trt.float32 else np.float32
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=np.float32), dtype)
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def unary(self, x, op):
        return self.n.add_unary(x, op).get_output(0)

    def activate(self, x, kind):
        return self.n.add_activation(x, kind).get_output(0)

    def relu(self, x):
        return self.activate(x, trt.ActivationType.RELU)

    def gelu(self, x):
        return self.activate(x, trt.ActivationType.GELU_ERF)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = tuple(shape)
        if transpose is not None:
            layer.second_transpose = tuple(transpose)
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = tuple(order)
        return layer.get_output(0)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, tuple(start), tuple(size), (1,) * len(size)).get_output(0)

    def linear(self, x, name, bias=True, key=None):
        """``x @ W.T (+ b)``; FP8 when ``key`` names a quantized projection."""
        weight = self.weight(name + ".weight")
        if self.quant is not None and key is not None and self.quant.quantized(key):
            y = self.quant.project(self.n, x, weight, key)
        else:
            # The weight follows the input type: FP32 inputs keep an FP32 product.
            dtype = None if x.dtype == trt.float32 else np.float32
            w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape), dtype)
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        if bias:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))
                ),
            )
        return y

    def norm(self, x, name, eps):
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            x,
            self.constant(self.weight(name + ".weight").reshape(shape)),
            self.constant(self.weight(name + ".bias").reshape(shape)),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return layer.get_output(0)

    def rms(self, x, name, eps):
        # Statistics and the weight product in FP32.
        work = x.dtype
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        root = self.unary(self.add(mean, eps), trt.UnaryOperation.SQRT)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        value = self.mul(
            self.div(x, root), self.constant(self.weight(name + ".weight").reshape(shape), None)
        )
        return self.cast(value, work)

    def silu(self, x):
        return self.mul(x, self.activate(x, trt.ActivationType.SIGMOID))

    def gelu_tanh(self, x):
        inner = self.mul(
            self.add(x, self.mul(self.mul(self.mul(x, x), x), 0.044715)), np.sqrt(2 / np.pi)
        )
        return self.mul(
            self.mul(x, 0.5), self.add(self.activate(inner, trt.ActivationType.TANH), 1)
        )

    def output(self, x, name):
        if x.dtype == trt.bfloat16:
            x = self.cast(x, trt.float32)
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def attention(self, q, k, v, heads, kv_heads, head_dim, mask=None, scale=None, causal=False):
        """Multi-head attention; ``causal`` (bf16 text decoder) uses the TensorRT attention
        layer, otherwise explicit FP32 scores, ``mask`` and Softmax."""
        batch, qn, kn = q.shape[0], q.shape[1], k.shape[1]
        q = self.reshape(q, (batch, qn, heads, head_dim), (0, 2, 1, 3))
        k, v = [self.reshape(t, (batch, kn, kv_heads, head_dim), (0, 2, 1, 3)) for t in (k, v)]
        if heads != kv_heads:

            def repeat(t):
                t = self.reshape(t, (batch, kv_heads, 1, kn, head_dim))
                t = self.n.add_slice(
                    t,
                    (0, 0, 0, 0, 0),
                    (batch, kv_heads, heads // kv_heads, kn, head_dim),
                    (1, 1, 0, 1, 1),
                ).get_output(0)
                return self.reshape(t, (batch, heads, kn, head_dim))

            k, v = repeat(k), repeat(v)
        if causal:
            # TensorRT 11.5 cannot compile the explicit FP32-masked Softmax over 4480 bf16
            # rows; the attention layer applies the causal mask itself and does not scale.
            q = self.mul(q, head_dim**-0.5 if scale is None else scale)
            layer = self.n.add_attention(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, True)
            layer.decomposable = True
            out = layer.get_output(0)
            return self.reshape(self.transpose(out, (0, 2, 1, 3)), (batch, qn, heads * head_dim))
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        # Scaled scores, mask and Softmax in FP32.
        score = self.mul(self.cast(score, trt.float32), head_dim**-0.5 if scale is None else scale)
        if mask is not None:
            score = self.add(score, mask)
        softmax = self.n.add_softmax(score)
        softmax.axes = 8
        out = self.n.add_matrix_multiply(
            self.cast(softmax.get_output(0), v.dtype),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        return self.reshape(self.transpose(out, (0, 2, 1, 3)), (batch, qn, heads * head_dim))

    def mlp(self, x, p, key=None):
        """SwiGLU MLP; ``key`` (``layer.N.``) names its projections for quantization."""

        def stem(name):
            return None if key is None else key + name

        return self.linear(
            self.mul(
                self.silu(self.linear(x, p + ".gate_proj", False, stem("w_gate"))),
                self.linear(x, p + ".up_proj", False, stem("w_up")),
            ),
            p + ".down_proj",
            False,
            stem("w_down"),
        )

    def conv(self, x, name, stride=1, padding=0, deconv=False):
        w = self.weight(name + ".weight")
        bias = self.weight(name + ".bias") if name + ".bias" in self.w else trt.Weights()
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)
