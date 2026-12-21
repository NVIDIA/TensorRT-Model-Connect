# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No-prompt DINOv2 and DPT graph for the pinned Prompt Prompt Depth Anything checkpoint."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from . import graph as graph_ops


def _load_tensors(model_dir: Path) -> dict:
    paths = sorted(Path(model_dir).glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no safetensors under {model_dir}")
    tensors: dict = {}
    for path in paths:
        with safe_open(str(path), framework="numpy") as reader:
            for key in reader.keys():
                tensors[key] = reader.get_tensor(key)
    return tensors


def _count_encoder_layers(tensors: dict) -> int:
    """How many encoder layers the checkpoint actually carries."""
    indices = set()
    for key in tensors:
        if key.startswith("backbone.encoder.layer."):
            part = key.split(".")[3]
            if part.isdigit():
                indices.add(int(part))
    if not indices:
        raise ValueError("Prompt Depth Anything checkpoint has no backbone encoder layers")
    if sorted(indices) != list(range(len(indices))):
        raise ValueError("Prompt Depth Anything encoder layer indices are not contiguous")
    return len(indices)


def _require(tensors: dict, name: str) -> np.ndarray:
    if name not in tensors:
        raise KeyError(f"Prompt Depth Anything checkpoint is missing {name}")
    return np.asarray(tensors[name], dtype=np.float32)


def _project(network, x, tensors, name, work_np, quant=None):
    """One backbone projection (checkpoint name without ``.weight``), FP8 if ``quant`` says."""
    matmul = None if quant is None else quant.matmul(name)
    weight = None if matmul is not None else _require(tensors, f"{name}.weight")
    return graph_ops.add_linear(
        network, x, weight, _require(tensors, f"{name}.bias"), dtype=work_np, matmul=matmul
    )


def _backbone(network, image, tensors, cfg, work_np, quant=None):
    """DINOv2 ViT. Returns the hidden states at the configured tap layers.

    ``quant`` (a ``PromptDepthAnythingQuantContext``) routes its projections through FP8 Q/DQ.
    """
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    grid = cfg["patch_grid"]
    patch = cfg["patch_size"]
    eps = cfg["layer_norm_eps"]
    tokens = 1 + grid * grid

    # The patch embedding, class token and position add stay float32 at every precision and
    # the hidden state is rounded once, at the first layer's input (the dinov2 family measured
    # fp16 embeddings as a large share of the fp16 error).
    conv = network.add_convolution_nd(
        image,
        hidden,
        (patch, patch),
        trt.Weights(
            np.ascontiguousarray(
                _require(tensors, "backbone.embeddings.patch_embeddings.projection.weight"),
                dtype=np.float32,
            )
        ),
        trt.Weights(
            np.ascontiguousarray(
                _require(tensors, "backbone.embeddings.patch_embeddings.projection.bias"),
                dtype=np.float32,
            )
        ),
    )
    conv.stride_nd = (patch, patch)
    flat = network.add_shuffle(conv.get_output(0))
    flat.reshape_dims = (1, hidden, grid * grid)
    flat.second_transpose = (0, 2, 1)

    cls_token = graph_ops.add_constant(
        network,
        (1, 1, hidden),
        _require(tensors, "backbone.embeddings.cls_token").reshape(1, 1, hidden),
        dtype=np.float32,
    )
    sequence = network.add_concatenation([cls_token, flat.get_output(0)])
    sequence.axis = 1
    states = sequence.get_output(0)

    position = _require(tensors, "backbone.embeddings.position_embeddings").reshape(1, -1, hidden)
    if position.shape[1] != tokens:
        # Transformers 5.2 DINOv2 uses an explicit target size and FP32
        # bicubic interpolation with align_corners=False, without an offset.
        import torch

        native = math.isqrt(position.shape[1] - 1)
        if native * native != position.shape[1] - 1:
            raise ValueError("prompt_depth_anything positions do not form a patch grid")
        patch_positions = torch.from_numpy(position[:, 1:].copy()).reshape(
            1, native, native, hidden
        )
        patch_positions = (
            torch.nn.functional.interpolate(
                patch_positions.permute(0, 3, 1, 2),
                size=(grid, grid),
                mode="bicubic",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(1, grid * grid, hidden)
            .numpy()
        )
        position = np.concatenate((position[:, :1], patch_positions), axis=1)
    states = graph_ops.add_sum(
        network,
        states,
        graph_ops.add_constant(network, (1, tokens, hidden), position, dtype=np.float32),
    )
    if work_np != np.float32:
        states = network.add_cast(states, trt.float16).get_output(0)

    scale = 1.0 / math.sqrt(head_dim)
    taps: dict[int, object] = {}
    wanted = set(cfg["out_layer_indices"])
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"backbone.encoder.layer.{index}"
        residual = states
        normed = graph_ops.add_layer_norm(
            network,
            states,
            _require(tensors, f"{prefix}.norm1.weight"),
            _require(tensors, f"{prefix}.norm1.bias"),
            eps,
            dtype=work_np,
        )
        attention = f"{prefix}.attention.attention"
        qkv_w = np.concatenate(
            [_require(tensors, f"{attention}.{k}.weight") for k in ("query", "key", "value")],
            axis=0,
        )
        qkv_b = np.concatenate(
            [_require(tensors, f"{attention}.{k}.bias") for k in ("query", "key", "value")],
            axis=0,
        )
        qkv = graph_ops.add_linear(network, normed, qkv_w, qkv_b, dtype=work_np)
        qkv_shuf = network.add_shuffle(qkv)
        qkv_shuf.reshape_dims = (1, tokens, 3, heads, head_dim)
        qkv_shuf.second_transpose = (2, 0, 3, 1, 4)
        qkv_5d = qkv_shuf.get_output(0)
        query, key, value = (
            network.add_gather(
                qkv_5d,
                graph_ops.add_constant(network, (), np.array(i, dtype=np.int32), dtype=np.int32),
                0,
            ).get_output(0)
            for i in range(3)
        )
        context = graph_ops.merge_heads(
            network, graph_ops.add_attention(network, query, key, value, scale), tokens, hidden
        )
        projected = _project(network, context, tensors, f"{prefix}.attention.output.dense", work_np)
        projected = _layer_scale(network, projected, tensors, f"{prefix}.layer_scale1", work_np)
        states = graph_ops.add_sum(network, projected, residual)

        residual = states
        normed = graph_ops.add_layer_norm(
            network,
            states,
            _require(tensors, f"{prefix}.norm2.weight"),
            _require(tensors, f"{prefix}.norm2.bias"),
            eps,
            dtype=work_np,
        )
        inner = graph_ops.add_gelu(
            network, _project(network, normed, tensors, f"{prefix}.mlp.fc1", work_np, quant)
        )
        outer = _project(network, inner, tensors, f"{prefix}.mlp.fc2", work_np, quant)
        outer = _layer_scale(network, outer, tensors, f"{prefix}.layer_scale2", work_np)
        states = graph_ops.add_sum(network, outer, residual)

        if index in wanted:
            taps[index] = states

    missing = wanted - set(taps)
    if missing:
        raise ValueError(f"Prompt Depth Anything tap layers {sorted(missing)} are past the encoder")

    # Dinov2Backbone applies its final layernorm to every tapped state
    # (apply_layernorm defaults to True and the checkpoint does not override it).
    # Without this the neck still builds and still yields a plausible depth map,
    # just a wrong one.
    gamma = _require(tensors, "backbone.layernorm.weight")
    beta = _require(tensors, "backbone.layernorm.bias")
    return [
        graph_ops.add_layer_norm(network, taps[index], gamma, beta, eps, dtype=work_np)
        for index in cfg["out_layer_indices"]
    ]


def _layer_scale(network, branch, tensors: dict, prefix: str, work_np):
    """DINOv2 scales each residual branch per channel before adding it back."""
    lambda1 = _require(tensors, f"{prefix}.lambda1")
    width = int(lambda1.size)
    weights = graph_ops.add_constant(
        network, (1, 1, width), lambda1.reshape(1, 1, width), dtype=work_np
    )
    return network.add_elementwise(branch, weights, trt.ElementWiseOperation.PROD).get_output(0)


def _reassemble(network, taps, tensors, cfg, work_np):
    """Drop the class token, lay the patches back out as a map, project and resize."""
    grid = cfg["patch_grid"]
    hidden = cfg["hidden_size"]
    outputs = []
    for index, (state, factor) in enumerate(zip(taps, cfg["reassemble_factors"])):
        prefix = f"neck.reassemble_stage.layers.{index}"
        trimmed = network.add_slice(state, (0, 1, 0), (1, grid * grid, hidden), (1, 1, 1))
        feature = graph_ops.tokens_to_feature_map(
            network, trimmed.get_output(0), grid, grid, hidden
        )
        feature = graph_ops.add_conv2d(
            network,
            feature,
            _require(tensors, f"{prefix}.projection.weight"),
            _require(tensors, f"{prefix}.projection.bias"),
            dtype=work_np,
        )
        if factor > 1.0:
            step = int(round(factor))
            feature = graph_ops.add_deconv2d(
                network,
                feature,
                _require(tensors, f"{prefix}.resize.weight"),
                _require(tensors, f"{prefix}.resize.bias"),
                (step, step),
                dtype=work_np,
            )
        elif factor < 1.0:
            step = int(round(1.0 / factor))
            feature = graph_ops.add_conv2d(
                network,
                feature,
                _require(tensors, f"{prefix}.resize.weight"),
                _require(tensors, f"{prefix}.resize.bias"),
                stride=(step, step),
                padding=(1, 1),
                dtype=work_np,
            )
        outputs.append(feature)
    return outputs


def _residual_unit(network, x, tensors, prefix, work_np):
    """Pre-activation residual unit: conv2(relu(conv1(relu(x)))) + x."""
    hidden = graph_ops.add_relu(network, x)
    hidden = graph_ops.add_conv2d(
        network,
        hidden,
        _require(tensors, f"{prefix}.convolution1.weight"),
        _require(tensors, f"{prefix}.convolution1.bias"),
        padding=(1, 1),
        dtype=work_np,
    )
    hidden = graph_ops.add_relu(network, hidden)
    hidden = graph_ops.add_conv2d(
        network,
        hidden,
        _require(tensors, f"{prefix}.convolution2.weight"),
        _require(tensors, f"{prefix}.convolution2.bias"),
        padding=(1, 1),
        dtype=work_np,
    )
    return graph_ops.add_sum(network, hidden, x)


def _neck_convs(network, features, tensors, work_np):
    """Each reassembled tap is mapped to the fusion width by a bias-free 3x3."""
    return [
        graph_ops.add_conv2d(
            network,
            feature,
            _require(tensors, f"neck.convs.{index}.weight"),
            None,
            padding=(1, 1),
            dtype=work_np,
        )
        for index, feature in enumerate(features)
    ]


def _fusion(network, features, tensors, cfg, work_np, sizes):
    """Walk the taps deepest first, upsampling each fused map onto the next one."""
    ordered = list(reversed(features))
    ordered_sizes = list(reversed(sizes))
    fused = None
    for index, feature in enumerate(ordered):
        prefix = f"neck.fusion_stage.layers.{index}"
        if fused is None:
            hidden = feature
        else:
            # The residual is brought onto the running map's own grid, with
            # align_corners=False, before the unit is applied. Compare the actual
            # tensors: the running map has already been upsampled by the previous
            # layer, so deriving the target from the tap sizes gets it backwards.
            residual = feature
            fused_shape = tuple(int(v) for v in fused.shape)[-2:]
            residual_shape = tuple(int(v) for v in residual.shape)[-2:]
            if residual_shape != fused_shape:
                residual = graph_ops.add_resize_to(
                    network, residual, fused_shape, align_corners=False
                )
            residual = _residual_unit(
                network, residual, tensors, f"{prefix}.residual_layer1", work_np
            )
            hidden = graph_ops.add_sum(network, fused, residual)
        hidden = _residual_unit(network, hidden, tensors, f"{prefix}.residual_layer2", work_np)
        # Upsample onto the next shallower tap, or by two on the last layer.
        target = (
            ordered_sizes[index + 1]
            if index + 1 < len(ordered_sizes)
            else (ordered_sizes[index][0] * 2, ordered_sizes[index][1] * 2)
        )
        hidden = graph_ops.add_resize_to(network, hidden, target, align_corners=True)
        fused = graph_ops.add_conv2d(
            network,
            hidden,
            _require(tensors, f"{prefix}.projection.weight"),
            _require(tensors, f"{prefix}.projection.bias"),
            dtype=work_np,
        )
    return fused


def _head(network, fused, tensors, cfg, work_np):
    hidden = graph_ops.add_conv2d(
        network,
        fused,
        _require(tensors, "head.conv1.weight"),
        _require(tensors, "head.conv1.bias"),
        padding=(1, 1),
        dtype=work_np,
    )
    target = (cfg["patch_grid"] * cfg["patch_size"], cfg["patch_grid"] * cfg["patch_size"])
    hidden = graph_ops.add_resize_to(network, hidden, target, align_corners=True)
    hidden = graph_ops.add_conv2d(
        network,
        hidden,
        _require(tensors, "head.conv2.weight"),
        _require(tensors, "head.conv2.bias"),
        padding=(1, 1),
        dtype=work_np,
    )
    hidden = graph_ops.add_relu(network, hidden)
    hidden = graph_ops.add_conv2d(
        network,
        hidden,
        _require(tensors, "head.conv3.weight"),
        _require(tensors, "head.conv3.bias"),
        dtype=work_np,
    )
    # The checkpoint's metric head uses sigmoid. With no prompt there is
    # no prompt normalization/denormalization or learned prompt residual.
    return graph_ops.add_sigmoid(network, hidden)


def _build_network(network, tensors: dict, cfg: dict, work_np, work_trt, quant=None):
    pixel_values = network.add_input(
        "pixel_values", trt.float32, (1, 3, cfg["image_size"], cfg["image_size"])
    )
    taps = _backbone(network, pixel_values, tensors, cfg, work_np, quant)
    features = _reassemble(network, taps, tensors, cfg, work_np)

    # Spatial size of each tap after its reassemble factor, needed because the
    # fusion stage upsamples onto the next tap rather than by a fixed ratio.
    grid = cfg["patch_grid"]
    sizes = []
    for factor in cfg["reassemble_factors"]:
        if factor >= 1.0:
            side = int(round(grid * factor))
        else:
            side = int(math.ceil(grid / round(1.0 / factor)))
        sizes.append((side, side))

    features = _neck_convs(network, features, tensors, work_np)
    fused = _fusion(network, features, tensors, cfg, work_np, sizes)
    depth = _head(network, fused, tensors, cfg, work_np)

    if depth.dtype != trt.float32:
        depth = network.add_cast(depth, trt.float32).get_output(0)
    depth.name = "predicted_depth"
    network.mark_output(depth)


def resolve(root):
    root = Path(root)
    model = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if model.get("model_type") != "prompt_depth_anything" or model.get("architectures") != [
        "PromptDepthAnythingForDepthEstimation"
    ]:
        raise ValueError("prompt_depth_anything requires its exact depth-estimation architecture")
    backbone = model["backbone_config"]
    if (
        backbone.get("model_type") != "dinov2"
        or backbone.get("reshape_hidden_states", True)
        or not backbone.get("apply_layernorm", True)
        or backbone.get("use_swiglu_ffn", False)
        or backbone.get("hidden_act", "gelu") != "gelu"
        or model.get("depth_estimation_type") != "metric"
        or model.get("head_in_index", -1) != -1
        or model.get("use_timm_backbone", False)
    ):
        raise NotImplementedError(
            "prompt_depth_anything supports the DINOv2 GELU backbone and metric no-prompt head"
        )
    size = processor.get("size")
    if (
        not isinstance(size, dict)
        or size.get("height") != size.get("width")
        or type(size.get("height")) is not int
        or size["height"] <= 0
    ):
        raise ValueError("prompt_depth_anything requires a positive square processor size")
    patch = model.get("patch_size", 14)
    hidden, heads = backbone["hidden_size"], backbone["num_attention_heads"]
    if (
        type(patch) is not int
        or patch <= 0
        or size["height"] % patch
        or hidden <= 0
        or heads <= 0
        or hidden % heads
        or backbone.get("patch_size", 14) != patch
        or processor.get("ensure_multiple_of") != patch
    ):
        raise ValueError("prompt_depth_anything patch grid and attention heads disagree")
    if (
        processor.get("resample") != 3
        or not processor.get("keep_aspect_ratio")
        or processor.get("do_pad", False)
        or any(not processor.get(k, True) for k in ("do_resize", "do_rescale", "do_normalize"))
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
        or processor.get("image_mean") != [0.485, 0.456, 0.406]
        or processor.get("image_std") != [0.229, 0.224, 0.225]
    ):
        raise NotImplementedError(
            "prompt_depth_anything requires its Pillow bicubic ImageNet processor"
        )
    depth = backbone.get("num_hidden_layers", 12)
    taps = backbone.get("out_indices")
    if (
        type(depth) is not int
        or depth <= 0
        or not isinstance(taps, list)
        or len(taps) != 4
        or len(set(taps)) != 4
        or any(type(t) is not int or not 1 <= t <= depth for t in taps)
        or taps != sorted(taps)
        or model.get("reassemble_factors") != [4, 2, 1, 0.5]
        or model.get("reassemble_hidden_size") != hidden
        or len(model.get("neck_hidden_sizes", [])) != 4
    ):
        raise ValueError("prompt_depth_anything requires four ordered backbone and DPT taps")
    eps = backbone.get("layer_norm_eps", 1e-6)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("prompt_depth_anything normalization epsilon must be positive")
    cfg = dict(
        hidden_size=hidden,
        num_attention_heads=heads,
        head_dim=hidden // heads,
        num_hidden_layers=depth,
        layer_norm_eps=eps,
        patch_size=patch,
        image_size=size["height"],
        patch_grid=size["height"] // patch,
        out_layer_indices=[t - 1 for t in taps],
        reassemble_factors=model["reassemble_factors"],
    )
    runtime = dict(
        input_image_h=size["height"],
        input_image_w=size["width"],
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
    )
    return cfg, runtime


# Work type per build precision. fp16 (the default) keeps float32 engine I/O, embeddings and
# layer-norm statistics.
_WORK_TYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_engine(tensors, cfg, *, precision="fp16", verbose=False, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(
            settings, "all_build_routes", ""
        ):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    work_np, work_trt = _WORK_TYPES[precision]
    _build_network(network, tensors, cfg, work_np, work_trt, quant_ctx)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("prompt_depth_anything engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "monocular_depth" or request.backend != "trt":
        raise ValueError("prompt_depth_anything supports monocular_depth on TensorRT")
    precision = str(request.precision).lower()
    if precision not in _WORK_TYPES:
        raise NotImplementedError(f"prompt_depth_anything builds fp16 or fp32, got {precision}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"prompt_depth_anything supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("prompt_depth_anything does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("prompt_depth_anything supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError(
            "prompt_depth_anything does not support language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    if any(
        v is not None and v != cfg["image_size"]
        for v in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("prompt_depth_anything uses the checkpoint processor resolution")
    tensors = _load_tensors(Path(request.model_dir))
    if _count_encoder_layers(tensors) != cfg["num_hidden_layers"]:
        raise ValueError("prompt_depth_anything checkpoint encoder depth disagrees with metadata")
    writer.set_header(family="prompt_depth_anything", task=request.task, backend=request.backend)
    # fp8: the backbone projections are quantized from the original checkpoint, one at a time,
    # with the stored activation scales. FP8 weights are never stored.
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import quantize_prompt_depth_anything

        quant_ctx = quantize_prompt_depth_anything(tensors, cfg, "fp8")
    writer.add_bytes(
        "engine.plan",
        build_engine(
            tensors, cfg, precision=precision, verbose=request.verbose, quant_ctx=quant_ctx
        ),
    )
    writer.add_json("runtime.json", runtime)
