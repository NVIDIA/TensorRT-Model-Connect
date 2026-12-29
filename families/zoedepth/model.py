# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BEiT, DPT fusion, domain classifier and both unnormalized metric heads."""

import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

PRECISIONS = {"fp16": np.float16, "fp32": np.float32}


def numpy_type(x):
    return np.float16 if x.dtype == trt.float16 else np.float32


class Graph:
    def __init__(self, network, weights, dtype=np.float32):
        self.n = network
        self.w = weights
        # Work type of the stage being built; new float constants take this type.
        self.dtype = dtype
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"ZoeDepth checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"ZoeDepth checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=None):
        value = np.asarray(value, dtype=self.dtype if dtype is None else dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def cast(self, x, dtype):
        target = trt.float16 if dtype == np.float16 else trt.float32
        return x if x.dtype == target else self.n.add_cast(x, target).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=np.float32), numpy_type(x))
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

    def softplus(self, x):
        layer = self.n.add_activation(x, trt.ActivationType.SOFTPLUS)
        layer.alpha = 1.0
        layer.beta = 1.0
        return layer.get_output(0)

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

    def linear(self, x, name, *, bias=True):
        weight = self.weight(name + ".weight")
        dtype = numpy_type(x)
        w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape), dtype)
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,)), dtype
                ),
            )
        return y

    def norm(self, x, name, eps):
        # Layer norm statistics stay float32 in every precision.
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            self.cast(x, np.float32),
            self.constant(self.weight(name + ".weight").reshape(shape), np.float32),
            self.constant(self.weight(name + ".bias").reshape(shape), np.float32),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), numpy_type(x))

    def conv(self, x, name, stride=1, padding=0, deconv=False):
        dtype = numpy_type(x)
        w = self.weight(name + ".weight").astype(dtype)
        self.storage.append(w)
        if name + ".bias" in self.w:
            bias = self.weight(name + ".bias").astype(dtype)
            self.storage.append(bias)
        else:
            bias = trt.Weights(trt.float16 if dtype == np.float16 else trt.float32)
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

    def resize(self, x, size, align=True):
        layer = self.n.add_resize(x)
        layer.shape = tuple(x.shape[:-2]) + tuple(size)
        layer.resize_mode = trt.InterpolationMode.LINEAR
        layer.coordinate_transformation = (
            trt.ResizeCoordinateTransformation.ALIGN_CORNERS
            if align
            else trt.ResizeCoordinateTransformation.HALF_PIXEL
        )
        return layer.get_output(0)

    def softmax(self, x, axis):
        layer = self.n.add_softmax(x)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def reduce(self, x, op, axis):
        return self.n.add_reduce(x, op, 1 << axis, True).get_output(0)

    def attention(self, x, prefix, heads, *, beit=False, bias=None):
        length, hidden = int(x.shape[1]), int(x.shape[2])
        q, k, v = [
            self.reshape(
                self.linear(x, prefix + "." + kind, bias=not (beit and kind == "key")),
                (1, length, heads, hidden // heads),
                (0, 2, 1, 3),
            )
            for kind in ("query", "key", "value")
        ]
        scores = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = self.div(scores, math.sqrt(hidden // heads))
        if bias is not None:
            scores = self.add(scores, bias)
        y = self.n.add_matrix_multiply(
            self.softmax(scores, 3), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        y = self.reshape(self.transpose(y, (0, 2, 1, 3)), (1, length, hidden))
        return y if beit else self.linear(y, prefix + ".out_proj")


def relative_bias(g, name, old_grid, grid):
    table = g.weight(name + ".relative_position_bias_table")
    oh, ow = old_grid
    height, width = grid
    # The upstream table uses (old_width, old_height) in precisely this order.
    spatial = table[:-3].reshape(1, 2 * ow - 1, 2 * oh - 1, -1).transpose(0, 3, 1, 2)
    spatial = g.resize(g.constant(spatial), (2 * height - 1, 2 * width - 1), False)
    spatial = g.reshape(g.transpose(spatial, (0, 2, 3, 1)), (-1, table.shape[1]))
    table_tensor = g.cat([spatial, g.constant(table[-3:])], 0)
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    coords = np.stack([yy.reshape(-1), xx.reshape(-1)])
    delta = coords[:, :, None] - coords[:, None, :]
    indices = np.empty((height * width + 1,) * 2, dtype=np.int32)
    indices[1:, 1:] = (delta[0] + height - 1) * (2 * width - 1) + delta[1] + width - 1
    total = (2 * height - 1) * (2 * width - 1)
    indices[0, :] = total
    indices[:, 0] = total + 1
    indices[0, 0] = total + 2
    bias = g.n.add_gather(table_tensor, g.constant(indices, np.int32), 0).get_output(0)
    return g.reshape(
        g.transpose(bias, (2, 0, 1)), (1, table.shape[1], height * width + 1, height * width + 1)
    )


def backbone(g, image, config):
    c = config["backbone_config"]
    patch = c.get("patch_size", 16)
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    grid = (int(image.shape[2]) // patch, int(image.shape[3]) // patch)
    length = grid[0] * grid[1]
    # The patch embedding reads the float32 pixels in float32.
    x = g.conv(image, "backbone.embeddings.patch_embeddings.projection", patch)
    x = g.reshape(g.cast(x, g.dtype), (1, hidden, length), (0, 2, 1))
    x = g.cat([g.constant(g.weight("backbone.embeddings.cls_token")), x], 1)
    old_size = c.get("image_size", 224)
    old_size = [old_size, old_size] if isinstance(old_size, int) else old_size
    old_grid = (old_size[0] // patch, old_size[1] // patch)
    taps = []
    for index in range(c["num_hidden_layers"]):
        p = f"backbone.encoder.layer.{index}"
        normed = g.norm(x, p + ".layernorm_before", c.get("layer_norm_eps", 1e-12))
        bias = relative_bias(g, p + ".attention.attention.relative_position_bias", old_grid, grid)
        y = g.attention(normed, p + ".attention.attention", heads, beit=True, bias=bias)
        y = g.linear(y, p + ".attention.output.dense")
        y = g.mul(y, g.constant(g.weight(p + ".lambda_1").reshape(1, 1, hidden)))
        x = g.add(x, y)
        y = g.norm(x, p + ".layernorm_after", c.get("layer_norm_eps", 1e-12))
        y = g.linear(g.gelu(g.linear(y, p + ".intermediate.dense")), p + ".output.dense")
        x = g.add(x, g.mul(y, g.constant(g.weight(p + ".lambda_2").reshape(1, 1, hidden))))
        if index + 1 in c["out_indices"]:
            taps.append(x)
    return taps, grid


def residual(g, x, p):
    y = g.conv(g.relu(x), p + ".convolution1", padding=1)
    return g.add(x, g.conv(g.relu(y), p + ".convolution2", padding=1))


def neck(g, taps, grid, config):
    features = []
    for i, (x, factor) in enumerate(zip(taps, config["reassemble_factors"])):
        length, hidden = grid[0] * grid[1], int(x.shape[-1])
        cls = g.slice(x, (0, 0, 0), (1, 1, hidden))
        # A zero-stride slice repeats the class token for each image patch.
        repeat = g.n.add_slice(cls, (0, 0, 0), (1, length, hidden), (1, 0, 1)).get_output(0)
        x = g.slice(x, (0, 1, 0), (1, length, hidden))
        x = g.gelu(g.linear(g.cat([x, repeat], 2), f"neck.reassemble_stage.readout_projects.{i}.0"))
        x = g.reshape(g.transpose(x, (0, 2, 1)), (1, hidden, *grid))
        p = f"neck.reassemble_stage.layers.{i}"
        x = g.conv(x, p + ".projection")
        if factor > 1:
            x = g.conv(x, p + ".resize", int(factor), deconv=True)
        elif factor < 1:
            x = g.conv(x, p + ".resize", int(1 / factor), 1)
        features.append(g.conv(x, f"neck.convs.{i}", padding=1))
    fused = []
    x = None
    for i, feature in enumerate(reversed(features)):
        p = f"neck.fusion_stage.layers.{i}"
        if x is None:
            x = feature
        else:
            feature = g.resize(feature, x.shape[-2:], False)
            x = g.add(x, residual(g, feature, p + ".residual_layer1"))
        x = residual(g, x, p + ".residual_layer2")
        x = g.resize(x, (int(x.shape[-2]) * 2, int(x.shape[-1]) * 2))
        x = g.conv(x, p + ".projection")
        fused.append(x)
    return fused, features[-1]


def projector(g, x, p):
    return g.conv(g.relu(g.conv(x, p + ".conv1")), p + ".conv2")


def classifier(g, x, config):
    p = "metric_head.patch_transformer"
    x = g.conv(x, p + ".embedding_convPxP")
    hidden, height, width = map(int, x.shape[1:])
    x = g.reshape(x, (1, hidden, height * width), (0, 2, 1))
    x = g.cat([g.constant(np.zeros((1, 1, hidden), np.float32)), x], 1)
    pos = np.arange(height * width + 1, dtype=np.float32)[:, None]
    index = np.arange(0, hidden, 2, dtype=np.float32)[None, :]
    phase = pos * np.exp(index * (-np.log(np.float32(10000)) / np.float32(hidden)))
    encoding = np.concatenate([np.sin(phase), np.cos(phase)], axis=1)[None]
    x = g.add(x, g.constant(encoding))
    for i in range(config["num_patch_transformer_layers"]):
        q = p + f".transformer_encoder.{i}"
        y = g.attention(x, q + ".self_attn", config["patch_transformer_num_attention_heads"])
        x = g.norm(g.add(x, y), q + ".norm1", 1e-5)
        y = g.linear(g.relu(g.linear(x, q + ".linear1")), q + ".linear2")
        x = g.norm(g.add(x, y), q + ".norm2", 1e-5)
    x = g.reshape(g.slice(x, (0, 0, 0), (1, 1, hidden)), (1, hidden))
    return g.linear(
        g.relu(g.linear(x, "metric_head.mlp_classifier.linear1")),
        "metric_head.mlp_classifier.linear2",
    )


def metric_branch(g, bottleneck, features, last, bin_embeddings, name, config):
    p = "metric_head"
    center = g.softplus(projector(g, bottleneck, p + f".seed_bin_regressors.{name}"))
    previous = bin_embeddings[0]
    for i, (feature, embedding) in enumerate(zip(features, bin_embeddings[1:])):
        a = p + f".attractors.{name}.{i}"
        x = g.add(embedding, g.resize(previous, embedding.shape[-2:]))
        attractors = g.softplus(projector(g, x, a))
        center = g.resize(center, embedding.shape[-2:])
        delta = g.constant(np.zeros(tuple(center.shape), np.float32))
        # MultipleMetricDepthEstimationHeads supplies its configured count as
        # n_bins. The unnormalized module retains n_attractors=16 in every
        # stage; its checkpoint convolution is the authoritative point count.
        point_count = int(attractors.shape[1])
        for j in range(point_count):
            point = g.slice(attractors, (0, j, 0, 0), (1, 1, *attractors.shape[-2:]))
            diff = g.sub(point, center)
            # The published forward calls inv_attractor with its defaults, not
            # the unused attractor_alpha/gamma attributes on the module.
            step = g.div(diff, g.add(g.mul(g.mul(diff, diff), 300.0), 1.0))
            delta = g.add(delta, step)
        center = g.add(center, g.div(delta, point_count))
        previous = embedding
    center = g.resize(center, last.shape[-2:])
    embedding = g.resize(previous, last.shape[-2:])
    q = p + f".conditional_log_binomial.{name}.mlp"
    x = g.softplus(g.conv(g.gelu(g.conv(g.cat([last, embedding], 1), q + ".0")), q + ".2"))
    size = tuple(x.shape[-2:])
    vals = [g.slice(x, (0, i, 0, 0), (1, 1, *size)) for i in range(4)]
    vals = [g.add(v, 1e-4) for v in vals]
    probability = g.div(vals[0], g.add(vals[0], vals[1]))
    temp = g.add(
        g.mul(g.div(vals[2], g.add(vals[2], vals[3])), config["max_temp"] - config["min_temp"]),
        config["min_temp"],
    )
    complement = g.sub(g.add(g.mul(probability, 0.0), 1.0), probability)
    probability = g.binary(probability, 1e-4, trt.ElementWiseOperation.MAX)
    complement = g.binary(complement, 1e-4, trt.ElementWiseOperation.MAX)
    bins = int(center.shape[1])
    k = np.arange(bins, dtype=np.float32)
    n = np.float32(bins - 1)
    nn, kk = n + np.float32(1e-7), k + np.float32(1e-7)
    log_binom = nn * np.log(nn) - kk * np.log(kk) - (nn - kk) * np.log(nn - kk + np.float32(1e-7))
    scores = g.add(
        g.constant(log_binom.reshape(1, bins, 1, 1)),
        g.mul(g.constant(k.reshape(1, bins, 1, 1)), g.unary(probability, trt.UnaryOperation.LOG)),
    )
    scores = g.add(
        scores,
        g.mul(
            g.constant((n - k).reshape(1, bins, 1, 1)), g.unary(complement, trt.UnaryOperation.LOG)
        ),
    )
    weights = g.softmax(g.div(scores, temp), 1)
    return g.reduce(g.mul(weights, center), trt.ReduceOperation.SUM, 1)


def network_outputs(g, image, config):
    taps, grid = backbone(g, image, config)
    features, bottleneck = neck(g, taps, grid, config)
    # The domain classifier and the bin-attractor heads (softplus, log-binomial, division)
    # always run in float32: in fp16 they produce non-finite depth on real images.
    g.dtype = np.float32
    features = [g.cast(x, np.float32) for x in features]
    bottleneck = g.cast(bottleneck, np.float32)
    last = g.conv(features[-1], "relative_head.conv1", padding=1)
    last = g.resize(last, (int(last.shape[-2]) * 2, int(last.shape[-1]) * 2))
    last = g.relu(g.conv(last, "relative_head.conv2", padding=1))
    bottleneck = g.conv(bottleneck, "metric_head.conv2")
    logits = classifier(g, bottleneck, config)
    embeddings = [projector(g, bottleneck, "metric_head.seed_projector")]
    embeddings += [projector(g, f, f"metric_head.projectors.{i}") for i, f in enumerate(features)]
    names = [c["name"] for c in config["bin_configurations"]]
    depths = [
        metric_branch(g, bottleneck, features, last, embeddings, name, config) for name in names
    ]
    # The reference votes on FP32 softmax probabilities. Equal votes select NYU.
    votes = g.softmax(logits, 1)
    choose_second = g.binary(
        g.slice(votes, (0, 1), (1, 1)),
        g.slice(votes, (0, 0), (1, 1)),
        trt.ElementWiseOperation.GREATER,
    )
    choose_second = g.reshape(choose_second, (1, 1, 1, 1))
    depth = g.n.add_select(choose_second, depths[1], depths[0]).get_output(0)
    outputs = {"predicted_depth": depth, "domain_logits": logits, "bottleneck": bottleneck}
    outputs.update({f"backbone_{i}": x for i, x in enumerate(taps)})
    outputs.update({f"fusion_{i}": x for i, x in enumerate(features)})
    outputs.update({f"metric_{name}": x for name, x in zip(names, depths)})
    return outputs


def build_engine(weights, config, height, width, *, debug=False, verbose=False, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, PRECISIONS[precision])
    image = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    outputs = network_outputs(graph, image, config)
    for name, value in outputs.items():
        if debug or name in {"predicted_depth", "domain_logits"}:
            value = graph.cast(value, np.float32)
            value.name = name
            network.mark_output(value)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("ZoeDepth TensorRT engine build failed")
    return bytes(plan)


def validate(config, processor):
    c = config.get("backbone_config", {})
    if config.get("model_type") != "zoedepth" or c.get("model_type") != "beit":
        raise ValueError("zoedepth requires its BEiT backbone")
    if (
        not c.get("use_relative_position_bias")
        or c.get("use_shared_relative_position_bias", False)
        or c.get("use_absolute_position_embeddings", False)
        or c.get("add_fpn", False)
        or c.get("reshape_hidden_states", True)
    ):
        raise ValueError("unsupported ZoeDepth BEiT embedding or feature topology")
    if c.get("hidden_act", "gelu") != "gelu":
        raise ValueError("zoedepth requires GELU in the BEiT backbone")
    taps = c.get("out_indices", [])
    if (
        c.get("layer_scale_init_value", 0.1) <= 0
        or len(taps) != 4
        or any(type(i) is not int or not 1 <= i <= c["num_hidden_layers"] for i in taps)
        or any(first >= second for first, second in zip(taps, taps[1:]))
        or c.get("out_features", [f"stage{i}" for i in taps]) != [f"stage{i}" for i in taps]
    ):
        raise ValueError("zoedepth requires four ordered BEiT encoder-layer feature taps")
    if config.get("head_in_index", -1) not in (-1, len(taps) - 1):
        raise ValueError("zoedepth relative head requires the final fusion feature")
    if (
        config.get("readout_type") != "project"
        or config.get("bin_centers_type") != "softplus"
        or config.get("attractor_kind") != "mean"
        or config.get("use_batch_norm_in_fusion_residual", False)
        or config.get("add_projection", False)
        or config.get("hidden_act") != "gelu"
    ):
        raise ValueError("unsupported ZoeDepth metric topology")
    if (
        config.get("reassemble_factors") != [4, 2, 1, 0.5]
        or config.get("num_patch_transformer_layers") != 4
        or config.get("patch_transformer_hidden_size") != 128
    ):
        raise ValueError("unsupported ZoeDepth fusion or domain classifier")
    bins = config.get("bin_configurations", [])
    if (
        len(bins) != 2
        or [b["name"] for b in bins] != ["nyu", "kitti"]
        or bins[0]["n_bins"] != bins[1]["n_bins"]
    ):
        raise ValueError("zoedepth requires matching NYU and KITTI bin counts")
    expected = {
        "do_pad": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "keep_aspect_ratio": True,
        "ensure_multiple_of": 32,
        "resample": 2,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "size": {"height": 384, "width": 512},
    }
    if any(processor.get(k) != v for k, v in expected.items()) or not math.isclose(
        processor.get("rescale_factor", 0), 1 / 255, rel_tol=1e-12
    ):
        raise ValueError("unsupported ZoeDepth image preprocessing")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("zoedepth does not support dynamic_kv_cache")
    if (
        request.task != "monocular_depth"
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision not in PRECISIONS
    ):
        raise ValueError("zoedepth supports fp16 or fp32 monocular_depth on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("zoedepth supports batch=1 and no parallel sharding")
    if (
        request.max_sequence_length not in {None, 1}
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.quantization not in {None, "none"}
    ):
        raise ValueError("zoedepth does not support sequence, cache, video or quantization options")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("zoedepth does not support max_prefill_tokens")
    height, width = request.image_height or 384, request.image_width or 512
    if height != 384 or width != 512:
        raise ValueError("zoedepth builds the 384x512 processed-image profile")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    validate(config, processor)
    weights = load_file(root / "model.safetensors")
    plan = build_engine(
        weights, config, height, width, verbose=request.verbose, precision=request.precision
    )
    writer.set_header(family="zoedepth", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {"schema_version": 1, "height": height, "width": width, "processor": processor},
    )
