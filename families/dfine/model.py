# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HGNetV2, hybrid encoder and fine-grained distribution refinement in TensorRT."""

import json
import math
from pathlib import Path
import re

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .graph import Graph


def load_weights(root):
    """Map the published pre-5.x checkpoint names to the owned graph names."""
    source = load_file(Path(root) / "model.safetensors")
    weights = {}
    for name, value in source.items():
        name = name.replace(".out_proj.", ".o_proj.")
        name = re.sub(r"layers\.(\d+)\.fc1\.", r"layers.\1.mlp.layers.0.", name)
        name = re.sub(r"layers\.(\d+)\.fc2\.", r"layers.\1.mlp.layers.1.", name)
        name = re.sub(r"encoder\.encoder\.(\d+)\.layers\.", r"encoder.aifi.\1.layers.", name)
        if name in weights:
            raise ValueError(f"D-FINE checkpoint has duplicate mapped tensor {name}")
        weights[name] = value
    return weights


def hgconv(g, x, p, stride=1, groups=1, activate=True):
    w = g.w[p + ".convolution.weight"]
    x = g.conv(x, p + ".convolution", stride, (w.shape[2] - 1) // 2, groups)
    x = g.bn(x, p + ".normalization")
    return g.relu(x) if activate else x


def hgnet(g, image, config):
    p = "model.backbone.model"
    x = hgconv(g, image, p + ".embedder.stem1", 2)
    x = g.n.add_padding_nd(x, (0, 0), (1, 1)).get_output(0)
    a = hgconv(g, x, p + ".embedder.stem2a")
    a = g.n.add_padding_nd(a, (0, 0), (1, 1)).get_output(0)
    a = hgconv(g, a, p + ".embedder.stem2b")
    pool = g.n.add_pooling_nd(x, trt.PoolingType.MAX, (2, 2))
    pool.stride_nd = (1, 1)
    x = g.cat([pool.get_output(0), a], 1)
    x = hgconv(g, x, p + ".embedder.stem3", 2)
    x = hgconv(g, x, p + ".embedder.stem4")
    outputs = []
    for i in range(4):
        q = p + f".encoder.stages.{i}"
        if config["stage_downsample"][i]:
            x = hgconv(g, x, q + ".downsample", 2, int(x.shape[1]), False)
        for j in range(config["stage_num_blocks"][i]):
            r = q + f".blocks.{j}"
            identity = x
            values = [x]
            for k in range(config["stage_numb_of_layers"][i]):
                s = r + f".layers.{k}"
                if config["stage_light_block"][i]:
                    x = hgconv(g, x, s + ".conv1", activate=False)
                    x = hgconv(g, x, s + ".conv2", groups=int(x.shape[1]))
                else:
                    x = hgconv(g, x, s)
                values.append(x)
            x = hgconv(g, g.cat(values, 1), r + ".aggregation.0")
            x = hgconv(g, x, r + ".aggregation.1")
            if j:
                x = g.add(x, identity)
        if i + 1 in config["out_indices"]:
            outputs.append(x)
    return outputs


def convnorm(g, x, p, stride=1, groups=1, activation=None):
    w = g.w[p + ".conv.weight"]
    x = g.bn(g.conv(x, p + ".conv", stride, (w.shape[2] - 1) // 2, groups), p + ".norm")
    return g.silu(x) if activation == "silu" else g.relu(x) if activation == "relu" else x


def csp(g, x, p, blocks):
    a, b = [convnorm(g, x, p + name, activation="silu") for name in (".conv1", ".conv2")]
    for i in range(blocks):
        q = p + f".bottlenecks.{i}"
        a = g.silu(g.add(convnorm(g, a, q + ".conv1"), convnorm(g, a, q + ".conv2")))
    x = g.add(a, b)
    return convnorm(g, x, p + ".conv3", activation="silu") if p + ".conv3.conv.weight" in g.w else x


def elan(g, x, p, blocks):
    x = convnorm(g, x, p + ".conv1", activation="silu")
    channels = int(x.shape[1]) // 2
    a = g.slice(x, (0, 0, 0, 0), (1, channels, *x.shape[-2:]))
    b = g.slice(x, (0, channels, 0, 0), (1, channels, *x.shape[-2:]))
    c = convnorm(g, csp(g, b, p + ".csp_rep1", blocks), p + ".conv2", activation="silu")
    d = convnorm(g, csp(g, c, p + ".csp_rep2", blocks), p + ".conv3", activation="silu")
    return convnorm(g, g.cat([a, b, c, d], 1), p + ".conv4", activation="silu")


def mlp(g, x, p, layers, activation="relu"):
    for i in range(layers):
        x = g.linear(x, p + f".layers.{i}")
        if i + 1 < layers:
            x = g.gelu(x) if activation == "gelu" else g.relu(x)
    return x


def attention(g, x, position, p, heads):
    length, hidden = map(int, x.shape[1:])
    posed = g.add(x, position) if position is not None else x
    q, k, v = [
        g.reshape(g.linear(source, p + name), (1, length, heads, hidden // heads), (0, 2, 1, 3))
        for source, name in ((posed, ".q_proj"), (posed, ".k_proj"), (x, ".v_proj"))
    ]
    scores = g.n.add_matrix_multiply(
        q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    scores = g.mul(scores, (hidden // heads) ** -0.5)
    context = g.n.add_matrix_multiply(
        g.softmax(scores, 3), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, length, hidden))
    return g.linear(context, p + ".o_proj")


def hybrid_encoder(g, features, config):
    p = "model.encoder"
    for i, level in enumerate(config["encode_proj_layers"]):
        x = features[level]
        channels, height, width = map(int, x.shape[1:])
        x = g.reshape(x, (1, channels, height * width), (0, 2, 1))
        y, xx = np.meshgrid(
            np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij"
        )
        omega = np.float32(1) / (
            np.float32(config["positional_encoding_temperature"])
            ** (np.arange(channels // 4, dtype=np.float32) / np.float32(channels // 4))
        )
        phase_y, phase_x = y.reshape(-1, 1) * omega, xx.reshape(-1, 1) * omega
        position = g.constant(
            np.concatenate(
                [np.sin(phase_y), np.cos(phase_y), np.sin(phase_x), np.cos(phase_x)], axis=1
            )[None]
        )
        for j in range(config["encoder_layers"]):
            q = p + f".aifi.{i}.layers.{j}"
            x = g.norm(
                g.add(
                    x,
                    attention(g, x, position, q + ".self_attn", config["encoder_attention_heads"]),
                ),
                q + ".self_attn_layer_norm",
                config["layer_norm_eps"],
            )
            x = g.norm(
                g.add(x, mlp(g, x, q + ".mlp", 2, "gelu")),
                q + ".final_layer_norm",
                config["layer_norm_eps"],
            )
        features[level] = g.reshape(g.transpose(x, (0, 2, 1)), (1, channels, height, width))
    fpn = [features[-1]]
    blocks = round(3 * config["depth_mult"])
    for i in range(2):
        top = convnorm(g, fpn[-1], p + f".lateral_convs.{i}")
        fpn[-1] = top
        fpn.append(
            elan(g, g.cat([g.nearest(top), features[1 - i]], 1), p + f".fpn_blocks.{i}", blocks)
        )
    fpn.reverse()
    pan = [fpn[0]]
    for i in range(2):
        down = convnorm(g, pan[-1], p + f".downsample_convs.{i}.conv1")
        down = convnorm(g, down, p + f".downsample_convs.{i}.conv2", 2, int(down.shape[1]))
        pan.append(elan(g, g.cat([down, fpn[i + 1]], 1), p + f".pan_blocks.{i}", blocks))
    return pan


def deformable(g, query, memory, references, shapes, prefix, config):
    queries, hidden = map(int, query.shape[1:])
    heads = config["decoder_attention_heads"]
    points = config["decoder_n_points"]
    total_points = sum(points)
    offsets = g.reshape(
        g.linear(query, prefix + ".sampling_offsets"), (1, queries, heads, total_points, 2)
    )
    weights = g.softmax(
        g.reshape(
            g.linear(query, prefix + ".attention_weights"), (1, queries, heads, total_points)
        ),
        3,
    )
    # The checkpoint retains this buffer with values that differ from newly
    # initialized 1/n. They are part of the published attention computation.
    scale = g.weight(prefix + ".num_points_scale").reshape(1, 1, 1, total_points, 1)
    xy = g.reshape(g.slice(references, (0, 0, 0), (1, queries, 2)), (1, queries, 1, 1, 2))
    wh = g.reshape(g.slice(references, (0, 0, 2), (1, queries, 2)), (1, queries, 1, 1, 2))
    offset = g.mul(g.mul(g.mul(offsets, g.constant(scale)), wh), config["decoder_offset_scale"])
    grid = g.sub(g.mul(g.add(xy, offset), 2.0), 1.0)
    sampled = []
    start = point_start = 0
    for (height, width), count in zip(shapes, points):
        chunk = g.slice(memory, (0, start, 0), (1, height * width, hidden))
        value = g.reshape(chunk, (height * width, heads, hidden // heads), (1, 2, 0))
        value = g.reshape(value, (heads, hidden // heads, height, width))
        level_grid = g.slice(grid, (0, 0, 0, point_start, 0), (1, queries, heads, count, 2))
        level_grid = g.reshape(level_grid, (queries, heads, count, 2), (1, 0, 2, 3))
        layer = g.n.add_grid_sample(value, level_grid)
        layer.interpolation_mode = trt.InterpolationMode.LINEAR
        layer.sample_mode = trt.SampleMode.FILL
        layer.align_corners = False
        sampled.append(layer.get_output(0))
        start += height * width
        point_start += count
    values = g.cat(sampled, 3)
    weights = g.reshape(g.transpose(weights, (0, 2, 1, 3)), (heads, 1, queries, total_points))
    output = g.reduce(g.mul(values, weights), trt.ReduceOperation.SUM, 3)
    return g.reshape(
        g.transpose(g.reshape(output, (heads, hidden // heads, queries)), (2, 0, 1)),
        (1, queries, hidden),
    )


def inverse_sigmoid(g, x):
    x = g.clamp(x, 0.0, 1.0)
    return g.unary(
        g.div(
            g.binary(x, 1e-5, trt.ElementWiseOperation.MAX),
            g.binary(g.sub(g.add(g.mul(x, 0), 1), x), 1e-5, trt.ElementWiseOperation.MAX),
        ),
        trt.UnaryOperation.LOG,
    )


def decode_boxes(g, reference, distance, scale):
    queries = int(reference.shape[1])
    xy = g.slice(reference, (0, 0, 0), (1, queries, 2))
    wh = g.slice(reference, (0, 0, 2), (1, queries, 2))
    lo = g.slice(distance, (0, 0, 0), (1, queries, 2))
    hi = g.slice(distance, (0, 0, 2), (1, queries, 2))
    low = g.sub(xy, g.mul(g.add(lo, 0.5 * scale), g.div(wh, scale)))
    high = g.add(xy, g.mul(g.add(hi, 0.5 * scale), g.div(wh, scale)))
    return g.cat([g.div(g.add(low, high), 2.0), g.sub(high, low)], 2)


def decoder(g, target, reference_logits, memory, shapes, config, outputs):
    p = "model.decoder"
    queries, hidden = map(int, target.shape[1:])
    reg = abs(float(g.weight(p + ".reg_scale")[0]))
    up = abs(float(g.weight(p + ".up")[0]))
    bins = config["max_num_bins"]
    upper = np.float32(up) * np.float32(reg)
    step = (upper + np.float32(1)) ** np.float32(2 / (bins - 2))
    left = [-(step ** np.float32(i)) + np.float32(1) for i in range(bins // 2 - 1, 0, -1)]
    right = [step ** np.float32(i) - np.float32(1) for i in range(1, bins // 2)]
    project = g.constant(
        np.asarray([-upper * 2, *left, 0, *right, upper * 2], np.float32).reshape(1, 1, 1, bins + 1)
    )
    references = g.sigmoid(reference_logits)
    previous = corners = None
    for i in range(config["decoder_layers"]):
        q = p + f".layers.{i}"
        position = g.clamp(mlp(g, references, p + ".query_pos_head", 2), -10.0, 10.0)
        x = g.norm(
            g.add(
                target,
                attention(g, target, position, q + ".self_attn", config["decoder_attention_heads"]),
            ),
            q + ".self_attn_layer_norm",
            config["layer_norm_eps"],
        )
        cross = deformable(
            g, g.add(x, position), memory, references, shapes, q + ".encoder_attn", config
        )
        gates = g.sigmoid(g.linear(g.cat([x, cross], 2), q + ".gateway.gate"))
        a, b = [g.slice(gates, (0, 0, start), (1, queries, hidden)) for start in (0, hidden)]
        x = g.norm(g.add(g.mul(a, x), g.mul(b, cross)), q + ".gateway.norm", 1e-5)
        x = g.norm(
            g.clamp(g.add(x, mlp(g, x, q + ".mlp", 2)), -65504.0, 65504.0),
            q + ".final_layer_norm",
            config["layer_norm_eps"],
        )
        if i == 0:
            initial = g.sigmoid(
                g.add(mlp(g, x, p + ".pre_bbox_head", 3), inverse_sigmoid(g, references))
            )
        source = x if previous is None else g.add(x, previous)
        next_corners = mlp(g, source, p + f".bbox_embed.{i}", 3)
        corners = next_corners if corners is None else g.add(next_corners, corners)
        distribution = g.softmax(g.reshape(corners, (1, queries, 4, bins + 1)), 3)
        distance = g.reshape(
            g.reduce(g.mul(distribution, project), trt.ReduceOperation.SUM, 3), (1, queries, 4)
        )
        references = decode_boxes(g, initial, distance, reg)
        outputs[f"decoder_hidden_{i}"] = x
        outputs[f"decoder_boxes_{i}"] = references
        target = previous = x
    logits = g.linear(x, p + f".class_embed.{config['decoder_layers'] - 1}")
    top_count = config["top_prob_values"]
    top = g.n.add_topk(distribution, trt.TopKOperation.MAX, top_count, 1 << 3).get_output(0)
    stats = g.cat([top, g.reduce(top, trt.ReduceOperation.AVG, 3)], 3)
    stats = g.reshape(stats, (1, queries, 4 * (top_count + 1)))
    quality = mlp(
        g, stats, p + f".lqe_layers.{config['decoder_layers'] - 1}.reg_conf", config["lqe_layers"]
    )
    outputs.update(logits=g.add(logits, quality), pred_boxes=references)


def network_outputs(g, image, config):
    outputs = {}
    features = hgnet(g, image, config["backbone_config"])
    outputs.update({f"backbone_{i}": value for i, value in enumerate(features)})
    projected = [
        g.bn(g.conv(x, f"model.encoder_input_proj.{i}.0"), f"model.encoder_input_proj.{i}.1")
        for i, x in enumerate(features)
    ]
    encoded = hybrid_encoder(g, projected, config)
    outputs.update({f"encoder_{i}": value for i, value in enumerate(encoded)})
    sources = [
        g.bn(
            g.conv(x, f"model.decoder_input_proj.{i}.0"),
            f"model.decoder_input_proj.{i}.1",
            config["batch_norm_eps"],
        )
        for i, x in enumerate(encoded)
    ]
    shapes = [tuple(map(int, x.shape[-2:])) for x in sources]
    hidden = config["d_model"]
    memory = g.cat(
        [g.reshape(x, (1, hidden, h * w), (0, 2, 1)) for x, (h, w) in zip(sources, shapes)], 1
    )
    anchors = []
    for i, (height, width) in enumerate(shapes):
        y, x = np.meshgrid(
            np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij"
        )
        xy = (np.stack([x, y], axis=2) + np.float32(0.5)) / np.array([width, height], np.float32)
        wh = np.full_like(xy, np.float32(0.05) * np.float32(2**i))
        anchors.append(np.concatenate([xy, wh], 2).reshape(1, height * width, 4))
    anchors = np.concatenate(anchors, 1)
    valid = np.all(
        (anchors > np.float32(0.01)) & (anchors < np.float32(0.99)), axis=2, keepdims=True
    )
    anchors = np.where(valid, np.log(anchors / (np.float32(1) - anchors)), np.finfo(np.float32).max)
    output_memory = g.norm(
        g.linear(g.mul(memory, g.constant(valid.astype(np.float32))), "model.enc_output.0"),
        "model.enc_output.1",
        config["layer_norm_eps"],
    )
    scores = g.linear(output_memory, "model.enc_score_head")
    coordinates = g.add(mlp(g, output_memory, "model.enc_bbox_head", 3), g.constant(anchors))
    rank = g.reshape(g.reduce(scores, trt.ReduceOperation.MAX, 2), (1, int(scores.shape[1])))
    indices = g.n.add_topk(rank, trt.TopKOperation.MAX, config["num_queries"], 1 << 1).get_output(1)
    indices = g.reshape(indices, (config["num_queries"],))
    target = g.n.add_gather(output_memory, indices, 1).get_output(0)
    references = g.n.add_gather(coordinates, indices, 1).get_output(0)
    outputs.update(
        enc_outputs_class=scores,
        enc_outputs_coord_logits=coordinates,
        init_reference_points=references,
    )
    decoder(g, target, references, memory, shapes, config, outputs)
    return outputs


def build_engine(weights, config, height, width, *, debug=False, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights)
    image = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    outputs = network_outputs(graph, image, config)
    for name, value in outputs.items():
        if debug or name in {"logits", "pred_boxes"}:
            if debug:
                value = network.add_identity(value).get_output(0)
            value.name = name
            network.mark_output(value)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("D-FINE TensorRT engine build failed")
    return bytes(plan)


def validate(config, processor):
    c = config.get("backbone_config", {})
    if (
        config.get("model_type") != "d_fine"
        or c.get("model_type") != "hgnet_v2"
        or c.get("use_learnable_affine_block")
    ):
        raise ValueError("dfine requires its HGNetV2 backbone without learnable affine blocks")
    if c.get("out_indices") != [2, 3, 4] or c.get("hidden_act") != "relu":
        raise ValueError("dfine requires three HGNetV2 feature levels")
    if (
        config.get("decoder_method") != "default"
        or config.get("normalize_before")
        or config.get("learn_initial_query")
        or config.get("layer_scale") != 1
        or config.get("eval_idx") != -1
    ):
        raise ValueError("unsupported D-FINE decoder topology")
    if (
        config.get("activation_function") != "silu"
        or config.get("encoder_activation_function") != "gelu"
        or config.get("decoder_activation_function") != "relu"
        or config.get("num_feature_levels") != 3
        or config.get("decoder_in_channels") != [config["encoder_hidden_dim"]] * 3
        or config.get("d_model") == config.get("encoder_hidden_dim")
    ):
        raise ValueError("unsupported D-FINE encoder or decoder projection topology")
    if (
        processor.get("size") != {"height": 640, "width": 640}
        or processor.get("resample") != 2
        or processor.get("do_normalize")
        or processor.get("do_pad")
        or not processor.get("do_rescale")
        or not processor.get("do_resize")
        or not math.isclose(processor.get("rescale_factor", 0), 1 / 255, rel_tol=1e-12)
    ):
        raise ValueError("unsupported D-FINE image preprocessing")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("dfine does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dfine does not support max_prefill_tokens")
    if (
        request.task != "object_detection"
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision != "fp32"
    ):
        raise ValueError("dfine supports FP32 object_detection on TensorRT")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise ValueError("dfine supports batch one without parallel sharding")
    if (
        request.max_sequence_length not in {None, 1}
        or request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("dfine does not support sequence, video or quantization options")
    height, width = request.image_height or 640, request.image_width or 640
    if height != 640 or width != 640:
        raise ValueError("dfine builds the published 640x640 image profile")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    validate(config, processor)
    weights = load_weights(root)
    class_width = weights[f"model.decoder.class_embed.{config['decoder_layers'] - 1}.weight"].shape[0]
    labels = config["id2label"]
    if set(labels) != {str(label) for label in range(class_width)}:
        raise ValueError("dfine checkpoint id2label keys must cover the class head outputs")
    plan = build_engine(weights, config, height, width, verbose=request.verbose)
    writer.set_header(family="dfine", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "height": height,
            "width": width,
            "queries": config["num_queries"],
            "labels": class_width,
            "id2label": labels,
        },
    )
