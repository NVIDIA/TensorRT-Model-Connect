# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ViViT tubelet projection, full spatiotemporal attention and class head.

The graph computes in fp16 (default) or fp32. In fp16 every layer norm takes its
statistics and affine term in fp32, and the engine still reads fp32 pixels and writes
fp32 logits, so the runtime and the bundle format are the same for both precisions.
"""

import json
from pathlib import Path
import numpy as np
import tensorrt as trt

from . import quantization as quantization_module

PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}
_NUMPY = {trt.float16: np.float16, trt.float32: np.float32}


def validate_config(raw):
    from transformers import VivitConfig

    c = VivitConfig.from_dict(raw).to_dict()
    if c["model_type"] != "vivit" or c["num_channels"] != 3 or c["hidden_act"] != "gelu_fast":
        raise ValueError("vivit requires RGB ViViT with gelu_fast")
    if c["hidden_size"] % c["num_attention_heads"] or c["num_hidden_layers"] <= 0:
        raise ValueError("vivit invalid encoder dimensions")
    if any(x <= 0 for x in c["tubelet_size"]) or len(c["tubelet_size"]) != 3:
        raise ValueError("vivit requires three positive tubelet dimensions")
    for n, p in zip((c["num_frames"], c["image_size"], c["image_size"]), c["tubelet_size"]):
        if n <= 0 or n % p:
            raise ValueError("vivit tubelets must divide the clip dimensions")
    return c


class Graph:
    def __init__(self, network, config, weights, debug=False, precision="fp32", quant=None):
        self.n, self.c, self.w, self.debug, self.quant = network, config, weights, debug, quant
        self.dtype, self.numpy_dtype = PRECISIONS[precision]
        self.half = precision == "fp16"
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"vivit missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"vivit nonfinite checkpoint tensor {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=None):
        """Constant in ``dtype``, by default the compute type of the encoder."""
        value = np.ascontiguousarray(value, dtype=self.numpy_dtype if dtype is None else dtype)
        self.storage.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def add(self, x, y):
        return self.n.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, x, value):
        c = self.constant(np.full((1,) * len(x.shape), value), _NUMPY[x.dtype])
        return self.n.add_elementwise(x, c, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(self, x, name, *, bias=True, short=None):
        w = self.weight(name + ".weight")
        offset = self.weight(name + ".bias") if bias else None
        rank = len(x.shape)
        if self.quant is not None and self.quant.should_quantize(short):
            y = self.quant.matmul(self.n, x, w, short)
        else:
            rhs = self.constant(w.T.reshape((1,) * (rank - 2) + tuple(w.T.shape)))
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.NONE
            ).get_output(0)
        if offset is not None:
            y = self.add(y, self.constant(offset.reshape((1,) * (rank - 1) + (-1,))))
        return y

    def norm(self, x, name):
        # fp16 encoders take the statistics and the affine term in fp32.
        source, rank = x.dtype, len(x.shape)
        shape = (1,) * (rank - 1) + (-1,)
        layer = self.n.add_normalization(
            self.cast(x, trt.float32),
            self.constant(self.weight(name + ".weight").reshape(shape), np.float32),
            self.constant(self.weight(name + ".bias").reshape(shape), np.float32),
            1 << (rank - 1),
        )
        layer.epsilon = self.c["layer_norm_eps"]
        return self.cast(layer.get_output(0), source)

    def output(self, x, name):
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def attention(self, x, name, short):
        tokens, channels = x.shape[1:]
        heads = self.c["num_attention_heads"]
        dim = channels // heads
        q, k, v = [
            self.reshape(
                self.linear(
                    x, name + ".attention." + part, bias=self.c["qkv_bias"], short=short + stem
                ),
                (1, tokens, heads, dim),
                (0, 2, 1, 3),
            )
            for part, stem in (("query", "q"), ("key", "k"), ("value", "v"))
        ]
        if self.half:
            # Scale the fp16 query before the product so that the scores stay finite.
            q = self.mul(q, dim**-0.5)
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probs = self.n.add_softmax(scores if self.half else self.mul(scores, dim**-0.5))
        probs.axes = 1 << 3
        context = self.n.add_matrix_multiply(
            probs.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merge = self.n.add_shuffle(context)
        merge.first_transpose = (0, 2, 1, 3)
        merge.reshape_dims = (1, tokens, channels)
        return self.linear(merge.get_output(0), name + ".output.dense", short=short + "o")

    def build(self):
        c = self.c
        frames, size, hidden = c["num_frames"], c["image_size"], c["hidden_size"]
        x = self.n.add_input("pixel_values", trt.float32, (1, 3, frames, size, size))
        x = self.cast(x, self.dtype)
        w = self.weight("vivit.embeddings.patch_embeddings.projection.weight")
        b = self.weight("vivit.embeddings.patch_embeddings.projection.bias")
        if self.half:
            w, b = w.astype(np.float16), b.astype(np.float16)
            self.storage += [w, b]
        layer = self.n.add_convolution_nd(
            x, hidden, tuple(c["tubelet_size"]), trt.Weights(w), trt.Weights(b)
        )
        layer.stride_nd = tuple(c["tubelet_size"])
        x = layer.get_output(0)
        tokens = int(np.prod(x.shape[2:]))
        x = self.reshape(x, (1, hidden, tokens), (0, 2, 1))
        if self.debug:
            self.output(x, "tubelets")
        concat = self.n.add_concatenation(
            [self.constant(self.weight("vivit.embeddings.cls_token")), x]
        )
        concat.axis = 1
        x = self.add(
            concat.get_output(0), self.constant(self.weight("vivit.embeddings.position_embeddings"))
        )
        if self.debug:
            self.output(x, "embeddings")
        for i in range(c["num_hidden_layers"]):
            p, short = f"vivit.encoder.layer.{i}", f"layer.{i}."
            x = self.add(
                x, self.attention(self.norm(x, p + ".layernorm_before"), p + ".attention", short)
            )
            y = self.linear(
                self.norm(x, p + ".layernorm_after"), p + ".intermediate.dense", short=short + "fc1"
            )
            # Match GELU-fast's published tanh formula and operation order.
            square = self.n.add_elementwise(y, y, trt.ElementWiseOperation.PROD).get_output(0)
            inner = self.add(self.constant(np.ones((1, 1, 1))), self.mul(square, 0.044715))
            scaled = self.mul(y, 0.7978845608)
            t = self.n.add_activation(
                self.n.add_elementwise(scaled, inner, trt.ElementWiseOperation.PROD).get_output(0),
                trt.ActivationType.TANH,
            ).get_output(0)
            y = self.n.add_elementwise(
                self.mul(y, 0.5),
                self.add(t, self.constant(np.ones((1, 1, 1)))),
                trt.ElementWiseOperation.PROD,
            ).get_output(0)
            x = self.add(x, self.linear(y, p + ".output.dense", short=short + "fc2"))
            if self.debug:
                self.output(x, f"layer_{i}")
        x = self.norm(x, "vivit.layernorm")
        if self.debug:
            self.output(x, "hidden")
        x = self.n.add_slice(x, (0, 0, 0), (1, 1, hidden), (1, 1, 1)).get_output(0)
        logits = self.linear(self.reshape(x, (1, hidden)), "classifier")
        self.output(self.cast(logits, trt.float32), "logits")


def compile_engine(config, weights, verbose=False, debug=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, config, weights, debug, precision, quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("vivit TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("vivit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("vivit does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if (
        request.task != "video_classification"
        or precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError("vivit requires video_classification, fp16 or fp32, and backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("max_sequence_length", request.max_sequence_length, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"vivit does not support {field}")
    quantization = None if request.quantization in (None, "none") else str(request.quantization)
    if quantization not in (None, "fp8"):
        raise NotImplementedError(f"vivit supports quantization fp8 or none, not {quantization}")
    if quantization is not None and precision != "fp16":
        # FP8 is measured and tested on the fp16 graph only (see the README).
        raise NotImplementedError("vivit quantization=fp8 builds on the fp16 graph")
    root = Path(request.model_dir)
    if quantization is not None:
        quantization_module.refuse_quantized_checkpoint(root)
    c = validate_config(json.loads((root / "config.json").read_text()))
    if c["num_frames"] != 32 or c["image_size"] != 224 or c["tubelet_size"] != [2, 16, 16]:
        raise ValueError("vivit supports 32 frames at 224x224 with 2x16x16 tubelets")
    if len(c["id2label"]) != 400:
        raise ValueError("vivit requires the 400-class Kinetics head")
    if (
        request.video_num_frames not in (None, 32)
        or request.image_height not in (None, 224)
        or request.image_width not in (None, 224)
    ):
        raise ValueError("vivit clip dimensions are fixed by the checkpoint")
    p = json.loads((root / "preprocessor_config.json").read_text())
    if (
        p.get("size") != {"shortest_edge": 256}
        or p.get("crop_size") != {"height": 224, "width": 224}
        or p.get("resample", 2) != 2
        or p.get("do_normalize", True)
        or p.get("rescale_factor", 1 / 127.5) != 1 / 127.5
        or not all(p.get(k, True) for k in ("do_resize", "do_center_crop", "do_rescale"))
        or not p.get("offset", True)
    ):
        raise ValueError("vivit requires the published bilinear resize, crop and offset rescaling")
    import torch
    from packaging.version import Version

    # GHSA-63cw-57p8-fm3p also affects the weights-only loader.
    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("vivit legacy checkpoint loading requires torch>=2.10.0")

    raw = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    weights = {k: v.detach().float().numpy() for k, v in raw.items()}
    quant = None
    if quantization is not None:
        quant = quantization_module.quant_context(c, weights, quantization)
    writer.set_header(family="vivit", task=request.task, backend=request.backend)
    writer.add_bytes(
        "classifier.plan",
        compile_engine(c, weights, request.verbose, precision=precision, quant=quant),
    )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            frames=32,
            image_size=224,
            num_classes=len(c["id2label"]),
            labels=c["id2label"],
        ),
    )
