# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one OmDet-Turbo zero-shot object-detection bundle.

Two TensorRT engines are packaged in each bundle:
* ``text_encoder.plan``: CLIP text encoder + text_projection with dynamic batch
  for both task prompt encoding and class label encoding;
* ``detector.plan``: timm Swin-Tiny vision backbone + hybrid FPN/PAN encoder +
  6-layer deformable transformer decoder with dynamic class count.

Both engines run in FP16 by default (``precision="fp32"`` keeps the FP32
engines). Engine inputs and outputs stay FP32, LayerNorm statistics and the box
coordinates run in FP32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open

from . import config as config_module
from .tokenizer import build_clip_tokenizer_json

_SUPPORTED_TASK = "image_text_to_boxes"
_DTYPES = {"fp32": np.float32, "fp16": np.float16}


def _expected_tensor_specs(cfg: dict) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
    """Return the exact expected checkpoint tensor dtypes and shapes for cfg."""
    specs: dict[str, tuple[np.dtype, tuple[int, ...]]] = {}
    f32 = np.dtype(np.float32)

    def add_linear(prefix: str, in_dim: int, out_dim: int, bias: bool = True):
        specs[f"{prefix}.weight"] = (f32, (out_dim, in_dim))
        if bias:
            specs[f"{prefix}.bias"] = (f32, (out_dim,))

    def add_ln(prefix: str, dim: int):
        specs[f"{prefix}.weight"] = (f32, (dim,))
        specs[f"{prefix}.bias"] = (f32, (dim,))

    def add_bn(prefix: str, dim: int):
        specs[f"{prefix}.weight"] = (f32, (dim,))
        specs[f"{prefix}.bias"] = (f32, (dim,))
        specs[f"{prefix}.running_mean"] = (f32, (dim,))
        specs[f"{prefix}.running_var"] = (f32, (dim,))

    def add_conv_bn(prefix: str, in_c: int, out_c: int, k: int):
        specs[f"{prefix}.conv.weight"] = (f32, (out_c, in_c, k, k))
        add_bn(f"{prefix}.norm", out_c)

    def add_csp_rep(prefix: str, in_c: int, out_c: int):
        add_conv_bn(f"{prefix}.conv1", in_c, out_c, 1)
        add_conv_bn(f"{prefix}.conv2", in_c, out_c, 1)
        for b in range(3):
            add_conv_bn(f"{prefix}.bottlenecks.{b}.conv1", out_c, out_c, 3)
            add_conv_bn(f"{prefix}.bottlenecks.{b}.conv2", out_c, out_c, 1)

    def add_mlp(prefix: str, dims: list[int]):
        for idx in range(len(dims) - 1):
            add_linear(f"{prefix}.layers.{idx}", dims[idx], dims[idx + 1])

    # Vision backbone (timm Swin-Tiny).
    swin = cfg["swin"]
    sp = "vision_backbone.vision_backbone._backbone"
    embed_dim = swin["embed_dim"]
    patch = swin["patch_size"]
    win = swin["window_size"]
    rel_len = (2 * win - 1) * (2 * win - 1)
    specs[f"{sp}.patch_embed.proj.weight"] = (f32, (embed_dim, 3, patch, patch))
    specs[f"{sp}.patch_embed.proj.bias"] = (f32, (embed_dim,))
    add_ln(f"{sp}.patch_embed.norm", embed_dim)
    for stage, depth in enumerate(swin["depths"]):
        dim = embed_dim * (2**stage)
        heads = swin["num_heads"][stage]
        if stage > 0:
            prev_dim = embed_dim * (2 ** (stage - 1))
            add_ln(f"{sp}.layers_{stage}.downsample.norm", 4 * prev_dim)
            specs[f"{sp}.layers_{stage}.downsample.reduction.weight"] = (f32, (dim, 4 * prev_dim))
        for b in range(depth):
            bp = f"{sp}.layers_{stage}.blocks.{b}"
            add_ln(f"{bp}.norm1", dim)
            add_linear(f"{bp}.attn.qkv", dim, 3 * dim)
            specs[f"{bp}.attn.relative_position_bias_table"] = (f32, (rel_len, heads))
            add_linear(f"{bp}.attn.proj", dim, dim)
            add_ln(f"{bp}.norm2", dim)
            add_linear(f"{bp}.mlp.fc1", dim, 4 * dim)
            add_linear(f"{bp}.mlp.fc2", 4 * dim, dim)
    for slot, ch in enumerate(cfg["encoder_in_channels"]):
        add_ln(f"vision_backbone.layer_norms.{slot}", ch)

    # Hybrid encoder.
    d_model = cfg["d_model"]
    num_levels = cfg["num_feature_levels"]
    for idx, ch in enumerate(cfg["encoder_in_channels"]):
        specs[f"encoder.channel_projection_layers.{idx}.0.weight"] = (f32, (d_model, ch, 1, 1))
        add_bn(f"encoder.channel_projection_layers.{idx}.1", d_model)
    for enc_idx in range(len(cfg["encoder_projection_indices"])):
        for l_idx in range(cfg["encoder_layers"]):
            lp = f"encoder.encoder.{enc_idx}.layers.{l_idx}"
            for proj in ("query", "key", "value", "out_proj"):
                add_linear(f"{lp}.self_attn.{proj}", d_model, d_model)
            add_ln(f"{lp}.self_attn_layer_norm", d_model)
            add_linear(f"{lp}.fc1", d_model, cfg["encoder_dim_feedforward"])
            add_linear(f"{lp}.fc2", cfg["encoder_dim_feedforward"], d_model)
            add_ln(f"{lp}.final_layer_norm", d_model)
    for idx in range(num_levels - 1):
        add_conv_bn(f"encoder.lateral_convs.{idx}", d_model, d_model, 1)
        add_csp_rep(f"encoder.fpn_blocks.{idx}", 2 * d_model, d_model)
        add_conv_bn(f"encoder.downsample_convs.{idx}", d_model, d_model, 3)
        add_csp_rep(f"encoder.pan_blocks.{idx}", 2 * d_model, d_model)

    # Language backbone (CLIP text model + projection).
    tc = cfg["text"]
    tp = "language_backbone.model.text_model"
    th = tc["hidden_size"]
    ti = tc["intermediate_size"]
    specs[f"{tp}.embeddings.token_embedding.weight"] = (f32, (tc["vocab_size"], th))
    specs[f"{tp}.embeddings.position_embedding.weight"] = (f32, (tc["max_position_embeddings"], th))
    for idx in range(tc["num_hidden_layers"]):
        lp = f"{tp}.encoder.layers.{idx}"
        add_ln(f"{lp}.layer_norm1", th)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            add_linear(f"{lp}.self_attn.{proj}", th, th)
        add_ln(f"{lp}.layer_norm2", th)
        add_linear(f"{lp}.mlp.fc1", th, ti)
        add_linear(f"{lp}.mlp.fc2", ti, th)
    add_ln(f"{tp}.final_layer_norm", th)
    specs["language_backbone.text_projection"] = (f32, (cfg["text_projection_in_dim"], cfg["text_projection_out_dim"]))

    # Decoder.
    cls_dim = cfg["class_embed_dim"]
    for idx in range(num_levels):
        specs[f"decoder.channel_projection_layers.{idx}.0.weight"] = (f32, (d_model, d_model, 1, 1))
        add_bn(f"decoder.channel_projection_layers.{idx}.1", d_model)
    add_linear("decoder.task_encoder.mlp.linear1", cls_dim, cfg["task_encoder_hidden_dim"])
    add_linear("decoder.task_encoder.mlp.linear2", cfg["task_encoder_hidden_dim"], cls_dim)
    add_ln("decoder.task_encoder.res1.norm1", cls_dim)
    if cls_dim != d_model:
        add_linear("decoder.task_project", cls_dim, d_model)
    add_linear("decoder.encoder_vision_features.0", d_model, d_model)
    add_ln("decoder.encoder_vision_features.1", d_model)
    add_linear("decoder.encoder_class_head", cls_dim, d_model)
    add_mlp("decoder.encoder_bbox_head", [d_model, d_model, d_model, 4])
    add_mlp("decoder.query_position_head", [4, 2 * d_model, d_model])

    deform_out = cfg["decoder_num_heads"] * num_levels * cfg["decoder_num_points"]
    for idx in range(cfg["decoder_num_layers"]):
        lp = f"decoder.layers.{idx}"
        for proj in ("query", "key", "value", "out_proj"):
            add_linear(f"{lp}.self_attn.{proj}", d_model, d_model)
        add_ln(f"{lp}.norm1", d_model)
        add_linear(f"{lp}.cross_attn.sampling_offsets", d_model, 2 * deform_out)
        add_linear(f"{lp}.cross_attn.attention_weights", d_model, deform_out)
        add_linear(f"{lp}.cross_attn.value_proj", d_model, d_model)
        add_linear(f"{lp}.cross_attn.output_proj", d_model, d_model)
        add_ln(f"{lp}.norm2", d_model)
        add_linear(f"{lp}.linear1", d_model, cfg["decoder_dim_feedforward"])
        add_linear(f"{lp}.linear2", cfg["decoder_dim_feedforward"], d_model)
        add_ln(f"{lp}.norm3", d_model)
        add_mlp(f"decoder.decoder_bbox_head.{idx}", [d_model, d_model, d_model, 4])
        add_linear(f"decoder.decoder_class_head.{idx}", cls_dim, d_model)

    return specs


def _load_and_validate_weights(model_dir: Path, cfg: dict) -> dict[str, np.ndarray]:
    """Validate safetensors header shapes/dtypes against cfg and load required FP32 tensors."""
    path = model_dir / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Missing OmDet-Turbo checkpoint weights: {path}")

    expected = _expected_tensor_specs(cfg)
    weights: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy") as reader:
        available = set(reader.keys())
        missing = sorted(set(expected) - available)
        if missing:
            raise KeyError(
                f"OmDet-Turbo checkpoint is missing {len(missing)} expected tensor(s): "
                + ", ".join(missing[:8])
            )
        for name, (exp_dtype, exp_shape) in expected.items():
            shape = tuple(reader.get_slice(name).get_shape())
            if shape != exp_shape:
                raise ValueError(f"OmDet-Turbo tensor {name} shape {shape} disagrees with config {exp_shape}")
            tensor = np.array(reader.get_tensor(name), copy=True)
            if tensor.dtype != exp_dtype:
                raise ValueError(f"OmDet-Turbo tensor {name} dtype {tensor.dtype} disagrees with {exp_dtype}")
            if not np.isfinite(tensor).all():
                raise ValueError(f"OmDet-Turbo tensor {name} contains non-finite values")
            weights[name] = tensor
    return weights


def build_text_engine(
    weights: dict[str, np.ndarray], cfg: dict, *, verbose: bool = False, dtype=np.float32
) -> bytes:
    """Build the CLIP text encoder TensorRT engine."""
    import tensorrt as trt

    from .graph import Graph
    from .text_builder import build_text_encoder

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, dtype)

    seq_len = cfg["text"]["max_position_embeddings"]
    max_batch = cfg["max_text_batch"]
    input_ids = network.add_input("input_ids", trt.int32, (-1, seq_len))
    eos_flat = network.add_input("eos_flat_indices", trt.int32, (-1,))

    last_hidden, class_emb = build_text_encoder(g, input_ids, eos_flat, weights, cfg)
    last_hidden = g.cast(last_hidden, np.float32)
    class_emb = g.cast(class_emb, np.float32)
    last_hidden.name = "last_hidden_state"
    class_emb.name = "class_embeddings"
    network.mark_output(last_hidden)
    network.mark_output(class_emb)

    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    opt_batch = min(8, max_batch)
    profile.set_shape("input_ids", (1, seq_len), (opt_batch, seq_len), (max_batch, seq_len))
    profile.set_shape("eos_flat_indices", (1,), (opt_batch,), (max_batch,))
    config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("omdet_turbo text_encoder engine build failed")
    return bytes(plan)


def build_detector_engine(
    weights: dict[str, np.ndarray], cfg: dict, *, verbose: bool = False, dtype=np.float32
) -> bytes:
    """Build the Swin + HybridEncoder + DeformableDecoder TensorRT engine."""
    import tensorrt as trt

    from .decoder_builder import build_decoder
    from .encoder_builder import build_hybrid_encoder
    from .graph import FP16_MAX, Graph
    from .swin_builder import build_vision_backbone

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, dtype)

    size = cfg["image_size"]
    cls_dim = cfg["class_embed_dim"]
    task_len = cfg["text"]["max_position_embeddings"]
    num_queries = cfg["num_queries"]
    max_classes = cfg["max_classes"]

    pixel_values = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    class_features = network.add_input("class_features", trt.float32, (1, -1, cls_dim))
    task_features = network.add_input("task_features", trt.float32, (1, task_len, cfg["text"]["hidden_size"]))
    task_attn_bias = network.add_input("task_attn_bias", trt.float32, (1, 1, 1, num_queries + task_len))

    # The runtime masks padded task tokens with a large negative bias: saturate
    # it to the FP16 range before the cast.
    attn_bias = task_attn_bias
    if g.dtype == np.float16:
        attn_bias = g.maximum(attn_bias, g.scalar(-FP16_MAX, 4, np.float32))
    vision_feats = build_vision_backbone(g, g.to_compute(pixel_values), weights, cfg)
    encoder_feats = build_hybrid_encoder(g, vision_feats, weights, cfg)
    class_logits, coord_logits = build_decoder(
        g,
        encoder_feats,
        g.to_compute(class_features),
        g.to_compute(task_features),
        g.to_compute(attn_bias),
        weights,
        cfg,
    )
    class_logits = g.cast(class_logits, np.float32)
    coord_logits = g.cast(coord_logits, np.float32)

    class_logits.name = "decoder_class_logits"
    coord_logits.name = "decoder_coord_logits"
    network.mark_output(class_logits)
    network.mark_output(coord_logits)

    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    opt_classes = min(8, max_classes)
    profile.set_shape("class_features", (1, 1, cls_dim), (1, opt_classes, cls_dim), (1, max_classes, cls_dim))
    config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("omdet_turbo detector engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build one OmDet-Turbo bundle."""
    if request.task != _SUPPORTED_TASK:
        raise ValueError(f"omdet_turbo supports only task={_SUPPORTED_TASK}")
    if request.backend != "trt":
        raise ValueError("omdet_turbo supports only backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("omdet_turbo does not support dynamic_kv_cache")
    if type(request.max_batch_size) is not int or request.max_batch_size != 1:
        raise NotImplementedError("omdet_turbo does not support max_batch_size != 1")
    if type(request.tensor_parallel_size) is not int or request.tensor_parallel_size != 1:
        raise NotImplementedError("omdet_turbo does not support tensor parallelism")
    if type(request.context_parallel_size) is not int or request.context_parallel_size != 1:
        raise NotImplementedError("omdet_turbo does not support context parallelism")
    if request.video_num_frames is not None:
        raise NotImplementedError("omdet_turbo does not support video_num_frames")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("omdet_turbo does not support quantization")
    if request.fp32_layers:
        raise NotImplementedError("omdet_turbo does not support fp32_layers overrides")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("omdet_turbo does not support mtp_seq_len")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("omdet_turbo does not support max_prefill_tokens")

    precision = str(request.precision).lower()
    if precision not in _DTYPES:
        raise ValueError(f"Unsupported omdet_turbo precision: {precision}")
    dtype = _DTYPES[precision]

    if request.image_height is None:
        height = config_module.DEFAULT_IMAGE_SIZE
    elif type(request.image_height) is not int:
        raise ValueError("omdet_turbo image_height must be an integer")
    else:
        height = request.image_height

    if request.image_width is None:
        width = config_module.DEFAULT_IMAGE_SIZE
    elif type(request.image_width) is not int:
        raise ValueError("omdet_turbo image_width must be an integer")
    else:
        width = request.image_width

    if height != width:
        raise NotImplementedError("omdet_turbo requires a square input image size")
    if height <= 0 or height % 32 != 0:
        raise ValueError("omdet_turbo image size must be a positive multiple of 32")

    model_dir = Path(request.model_dir)
    cfg = config_module.resolve(model_dir, image_size=height)
    if request.max_sequence_length is not None:
        if type(request.max_sequence_length) is not int:
            raise ValueError("omdet_turbo max_sequence_length must be an integer")
        if request.max_sequence_length != cfg["text"]["max_position_embeddings"]:
            raise NotImplementedError(
                "omdet_turbo text length is fixed to text_config.max_position_embeddings"
            )

    weights = _load_and_validate_weights(model_dir, cfg)
    tokenizer_json = build_clip_tokenizer_json(
        model_dir,
        expected_vocab_size=cfg["text"]["vocab_size"],
        expected_max_length=cfg["text"]["max_position_embeddings"],
    )

    writer.set_header(family="omdet_turbo", task=request.task, backend=request.backend)
    verbose = bool(request.verbose)
    writer.add_bytes("text_encoder.plan", build_text_engine(weights, cfg, verbose=verbose, dtype=dtype))
    writer.add_bytes("detector.plan", build_detector_engine(weights, cfg, verbose=verbose, dtype=dtype))
    writer.add_bytes("tokenizer.json", tokenizer_json)
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": height,
            "input_image_w": width,
            "image_mean": cfg["image_mean"],
            "image_std": cfg["image_std"],
            "pixel_scale": cfg["pixel_scale"],
            "vocab_size": cfg["text"]["vocab_size"],
            "max_text_len": cfg["text"]["max_position_embeddings"],
            "text_hidden_size": cfg["text"]["hidden_size"],
            "class_embed_dim": cfg["class_embed_dim"],
            "num_queries": cfg["num_queries"],
            "max_classes": cfg["max_classes"],
            "max_text_batch": cfg["max_text_batch"],
            "score_threshold": config_module.DEFAULT_SCORE_THRESHOLD,
            "nms_threshold": config_module.DEFAULT_NMS_THRESHOLD,
        },
    )
