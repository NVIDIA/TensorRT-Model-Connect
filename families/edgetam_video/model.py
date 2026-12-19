# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a self-contained EdgeTAM video tracking bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config as config_module
from . import graph as graph_module
from . import weights as weights_module
from .config import (
    MAX_OBJECT_POINTER_TOKENS,
    MAX_POINTS_PER_PROMPT,
    MAX_SPATIAL_MEMORY_FRAMES,
    EdgeTamVideoFamilyConfig,
)

FAMILY = "edgetam_video"
SUPPORTED_TASKS = frozenset(
    {
        "frames_points_to_mask_tracks",
        "frames_box_to_mask_tracks",
        "frames_mask_to_mask_tracks",
    }
)
SUPPORTED_PRECISIONS = frozenset({"fp32", "fp16"})


def _create_network(logger):
    import tensorrt as trt

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    bcfg = builder.create_builder_config()
    bcfg.builder_optimization_level = 3
    bcfg.clear_flag(trt.BuilderFlag.TF32)
    return builder, network, bcfg


def _serialize(
    builder,
    network,
    bcfg,
    label: str,
    expected_inputs: dict[
        str, tuple[object, tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]] | None]
    ],
    expected_outputs: dict[str, tuple[object, tuple[int, ...]]],
    profile=None,
) -> bytes:
    if network.num_inputs != len(expected_inputs):
        raise RuntimeError(
            f"{FAMILY} {label} declared {network.num_inputs} input(s), expected {len(expected_inputs)}"
        )
    seen_inputs: set[str] = set()
    for idx in range(network.num_inputs):
        inp = network.get_input(idx)
        if inp.name not in expected_inputs:
            raise RuntimeError(f"{FAMILY} {label} declared unexpected input {inp.name!r}")
        exp_dtype, exp_shape, exp_bounds = expected_inputs[inp.name]
        shape = tuple(int(d) for d in inp.shape)
        if inp.dtype != exp_dtype or shape != exp_shape:
            raise RuntimeError(
                f"{FAMILY} {label} input {inp.name!r} has ({inp.dtype}, {shape}), expected ({exp_dtype}, {exp_shape})"
            )
        if exp_bounds is not None:
            if profile is None:
                raise RuntimeError(
                    f"{FAMILY} {label} missing profile for dynamic input {inp.name!r}"
                )
            min_s, _, max_s = profile.get_shape(inp.name)
            if (tuple(int(d) for d in min_s), tuple(int(d) for d in max_s)) != exp_bounds:
                raise RuntimeError(
                    f"{FAMILY} {label} input {inp.name!r} profile bounds {(tuple(min_s), tuple(max_s))} != {exp_bounds}"
                )
        seen_inputs.add(inp.name)
    if seen_inputs != set(expected_inputs):
        raise RuntimeError(f"{FAMILY} {label} input set mismatch: {sorted(seen_inputs)}")

    if network.num_outputs != len(expected_outputs):
        raise RuntimeError(
            f"{FAMILY} {label} declared {network.num_outputs} output(s), expected {len(expected_outputs)}"
        )
    seen_outputs: set[str] = set()
    for idx in range(network.num_outputs):
        out = network.get_output(idx)
        if out.name not in expected_outputs:
            raise RuntimeError(f"{FAMILY} {label} declared unexpected output {out.name!r}")
        exp_dtype, exp_shape = expected_outputs[out.name]
        shape = tuple(int(d) for d in out.shape)
        if out.dtype != exp_dtype or shape != exp_shape:
            raise RuntimeError(
                f"{FAMILY} {label} output {out.name!r} has ({out.dtype}, {shape}), expected ({exp_dtype}, {exp_shape})"
            )
        seen_outputs.add(out.name)
    if seen_outputs != set(expected_outputs):
        raise RuntimeError(f"{FAMILY} {label} output set mismatch: {sorted(seen_outputs)}")

    plan = builder.build_serialized_network(network, bcfg)
    if plan is None:
        raise RuntimeError(f"{FAMILY} {label} TensorRT engine build failed")
    plan_view = memoryview(plan)
    if plan_view.nbytes <= 0 or plan_view.nbytes > (512 << 20):
        raise RuntimeError(
            f"{FAMILY} {label} serialized plan size {plan_view.nbytes} exceeds 512 MiB runtime limit"
        )
    return bytes(plan_view)


def _pack_constants(
    weights: dict[str, np.ndarray], cfg: EdgeTamVideoFamilyConfig
) -> tuple[bytes, dict[str, list[int]]]:
    entries: list[tuple[str, np.ndarray]] = [
        (
            "no_memory_embedding",
            weights["no_memory_embedding"].reshape(cfg.fpn_hidden_size),
        ),
        (
            "no_object_pointer",
            weights["no_object_pointer"].reshape(cfg.fpn_hidden_size),
        ),
        (
            "memory_temporal_positional_encoding",
            weights["memory_temporal_positional_encoding"].reshape(
                cfg.num_maskmem, cfg.memory_encoder_output_channels
            ),
        ),
        (
            "maskmem_pos_enc",
            graph_module.perceiver_output_pos_enc(cfg).reshape(
                cfg.spatial_memory_tokens_per_frame, cfg.memory_encoder_output_channels
            ),
        ),
        (
            "mask_downsample_weight",
            weights["mask_downsample.weight"].reshape(16),
        ),
        (
            "mask_downsample_bias",
            weights["mask_downsample.bias"].reshape(1),
        ),
    ]
    if cfg.enable_temporal_pos_encoding_for_object_pointers:
        entries.append(
            (
                "temporal_pe_proj_weight",
                weights["temporal_positional_encoding_projection_layer.weight"].reshape(
                    cfg.memory_encoder_output_channels, cfg.fpn_hidden_size
                ),
            )
        )
        entries.append(
            (
                "temporal_pe_proj_bias",
                weights["temporal_positional_encoding_projection_layer.bias"].reshape(
                    cfg.memory_encoder_output_channels
                ),
            )
        )

    chunks: list[bytes] = []
    offsets: dict[str, list[int]] = {}
    cursor = 0
    for name, arr in entries:
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        raw = f32.tobytes()
        offsets[name] = [cursor, len(raw)]
        chunks.append(raw)
        cursor += len(raw)
    return b"".join(chunks), offsets


def build(request, writer) -> None:
    """Build one EdgeTAM video mask-tracking bundle."""
    if request.family != FAMILY:
        raise ValueError(f"{FAMILY} builder received family={request.family!r}")
    if request.task not in SUPPORTED_TASKS:
        raise ValueError(f"{FAMILY} supports tasks {sorted(SUPPORTED_TASKS)}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only backend='trt', got {request.backend!r}")
    precision = str(request.precision).lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"{FAMILY} supports precisions {sorted(SUPPORTED_PRECISIONS)}, got {request.precision!r}"
        )
    if request.quantization not in {None, "none"}:
        raise NotImplementedError(
            f"{FAMILY} does not support quantization={request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError(f"{FAMILY} does not support fp32_layers overrides")
    if request.max_batch_size != 1:
        raise NotImplementedError(f"{FAMILY} supports max_batch_size=1 only")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError(f"{FAMILY} does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError(f"{FAMILY} does not support context parallelism")
    if request.dynamic_kv_cache:
        raise NotImplementedError("edgetam_video does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("edgetam_video does not support max_prefill_tokens")
    if request.video_num_frames is not None:
        raise NotImplementedError(
            f"{FAMILY} tracks arbitrary clip lengths without fixed video_num_frames"
        )
    if request.max_sequence_length is not None:
        raise NotImplementedError(f"{FAMILY} does not support max_sequence_length")
    if request.mtp_seq_len is not None:
        raise NotImplementedError(f"{FAMILY} does not support mtp_seq_len")
    if request.graph_transform is not None:
        raise NotImplementedError(f"{FAMILY} does not support external graph_transform")

    model_dir = Path(request.model_dir)
    cfg = config_module.load(model_dir)
    for supplied, name in (
        (request.image_height, "image_height"),
        (request.image_width, "image_width"),
    ):
        if supplied is not None and supplied != cfg.image_size:
            raise NotImplementedError(
                f"{FAMILY} builds at checkpoint image_size={cfg.image_size}; {name}={supplied} is unsupported"
            )

    import tensorrt as trt

    weights = weights_module.load(model_dir, cfg)
    logger = trt.Logger(trt.Logger.VERBOSE if bool(request.verbose) else trt.Logger.WARNING)

    feat_h, feat_w = cfg.backbone_feature_sizes[-1]
    hd = cfg.fpn_hidden_size
    md = cfg.memory_encoder_output_channels
    low = cfg.low_res_mask_size
    mt = cfg.num_mask_tokens
    sm_tok = cfg.spatial_memory_tokens_per_frame

    constants_blob, constant_offsets = _pack_constants(weights, cfg)
    constants_byte_length = len(constants_blob)
    writer.set_header(family="edgetam_video", task=request.task, backend=request.backend)
    writer.add_bytes("constants.bin", constants_blob)
    del constants_blob

    img = cfg.image_size
    b_vis, n_vis, c_vis = _create_network(logger)
    graph_module.populate_vision_encoder(n_vis, weights, cfg, precision=precision)
    vision_plan = _serialize(
        b_vis,
        n_vis,
        c_vis,
        "vision_encoder",
        {"pixel_values": (trt.float32, (1, 3, img, img), None)},
        {
            "feat_s0": (trt.float32, (1, hd // 8, low, low)),
            "feat_s1": (trt.float32, (1, hd // 4, feat_h * 2, feat_w * 2)),
            "vision_feats": (trt.float32, (1, hd, feat_h, feat_w)),
        },
    )
    writer.add_bytes("vision_encoder.plan", vision_plan)
    del vision_plan, b_vis, n_vis, c_vis

    b_ma, n_ma, c_ma = _create_network(logger)
    p_ma = b_ma.create_optimization_profile()
    graph_module.populate_memory_attention(n_ma, weights, cfg, precision=precision, profile=p_ma)
    if not p_ma or c_ma.add_optimization_profile(p_ma) < 0:
        raise RuntimeError(f"{FAMILY} memory_attention optimization profile is invalid")
    sm_bounds = ((1, 1, sm_tok, md), (1, MAX_SPATIAL_MEMORY_FRAMES, sm_tok, md))
    ptr_bounds = ((1, 1, md), (1, MAX_OBJECT_POINTER_TOKENS, md))
    memory_attention_plan = _serialize(
        b_ma,
        n_ma,
        c_ma,
        "memory_attention",
        {
            "vision_feats": (trt.float32, (1, hd, feat_h, feat_w), None),
            "spatial_mem": (trt.float32, (1, -1, sm_tok, md), sm_bounds),
            "spatial_mem_pos": (trt.float32, (1, -1, sm_tok, md), sm_bounds),
            "obj_ptr": (trt.float32, (1, -1, md), ptr_bounds),
            "obj_ptr_pos": (trt.float32, (1, -1, md), ptr_bounds),
            "obj_ptr_mask": (
                trt.float32,
                (1, 1, 1, -1),
                ((1, 1, 1, 1), (1, 1, 1, MAX_OBJECT_POINTER_TOKENS)),
            ),
        },
        {"conditioned_feats": (trt.float32, (1, hd, feat_h, feat_w))},
        profile=p_ma,
    )
    writer.add_bytes("memory_attention.plan", memory_attention_plan)
    del memory_attention_plan, b_ma, n_ma, c_ma, p_ma

    b_md, n_md, c_md = _create_network(logger)
    p_md = b_md.create_optimization_profile()
    graph_module.populate_mask_decoder(n_md, weights, cfg, precision=precision, profile=p_md)
    if not p_md or c_md.add_optimization_profile(p_md) < 0:
        raise RuntimeError(f"{FAMILY} mask_decoder optimization profile is invalid")
    mask_decoder_plan = _serialize(
        b_md,
        n_md,
        c_md,
        "mask_decoder",
        {
            "image_embeddings": (trt.float32, (1, hd, feat_h, feat_w), None),
            "feat_s0": (trt.float32, (1, hd // 8, low, low), None),
            "feat_s1": (trt.float32, (1, hd // 4, feat_h * 2, feat_w * 2), None),
            "point_coords": (
                trt.float32,
                (1, 1, -1, 2),
                ((1, 1, 1, 2), (1, 1, MAX_POINTS_PER_PROMPT, 2)),
            ),
            "point_labels": (
                trt.int32,
                (1, 1, -1),
                ((1, 1, 1), (1, 1, MAX_POINTS_PER_PROMPT)),
            ),
            "mask_input": (trt.float32, (1, 1, low, low), None),
            "has_mask_input": (trt.float32, (1, 1, 1, 1), None),
        },
        {
            "all_masks": (trt.float32, (1, mt, low, low)),
            "all_iou_scores": (trt.float32, (1, mt)),
            "all_obj_pointers": (trt.float32, (1, mt, hd)),
            "object_score_logits": (trt.float32, (1, 1)),
        },
        profile=p_md,
    )
    writer.add_bytes("mask_decoder.plan", mask_decoder_plan)
    del mask_decoder_plan, b_md, n_md, c_md, p_md

    b_me, n_me, c_me = _create_network(logger)
    graph_module.populate_memory_encoder(n_me, weights, cfg, precision=precision)
    memory_encoder_plan = _serialize(
        b_me,
        n_me,
        c_me,
        "memory_encoder",
        {
            "vision_feats": (trt.float32, (1, hd, feat_h, feat_w), None),
            "pred_masks_high_res": (trt.float32, (1, 1, img, img), None),
            "is_mask_from_pts": (trt.float32, (1, 1, 1, 1), None),
            "is_obj_appearing": (trt.float32, (1, 1, 1, 1), None),
        },
        {"maskmem_features": (trt.float32, (1, sm_tok, md))},
    )
    writer.add_bytes("memory_encoder.plan", memory_encoder_plan)
    del memory_encoder_plan, b_me, n_me, c_me

    writer.add_json(
        "runtime.json",
        {
            "primary_task": request.task,
            "precision": precision,
            "image_size": cfg.image_size,
            "low_res_mask_size": cfg.low_res_mask_size,
            "feature_height": feat_h,
            "feature_width": feat_w,
            "hidden_dim": cfg.fpn_hidden_size,
            "mem_dim": cfg.memory_encoder_output_channels,
            "num_mask_tokens": cfg.num_mask_tokens,
            "num_maskmem": cfg.num_maskmem,
            "spatial_memory_tokens_per_frame": cfg.spatial_memory_tokens_per_frame,
            "max_points_per_prompt": MAX_POINTS_PER_PROMPT,
            "max_spatial_memory_frames": MAX_SPATIAL_MEMORY_FRAMES,
            "max_object_pointer_tokens": MAX_OBJECT_POINTER_TOKENS,
            "max_object_pointers_in_encoder": cfg.max_object_pointers_in_encoder,
            "max_cond_frame_num": cfg.max_cond_frame_num,
            "multimask_output_in_sam": cfg.multimask_output_in_sam,
            "multimask_min_pt_num": cfg.multimask_min_pt_num,
            "multimask_max_pt_num": cfg.multimask_max_pt_num,
            "multimask_output_for_tracking": cfg.multimask_output_for_tracking,
            "dynamic_multimask_via_stability": cfg.decoder_dynamic_multimask_via_stability,
            "dynamic_multimask_stability_delta": cfg.decoder_dynamic_multimask_stability_delta,
            "dynamic_multimask_stability_thresh": cfg.decoder_dynamic_multimask_stability_thresh,
            "enable_temporal_pos_encoding_for_object_pointers": cfg.enable_temporal_pos_encoding_for_object_pointers,
            "rescale_factor": cfg.rescale_factor,
            "image_mean": list(cfg.image_mean),
            "image_std": list(cfg.image_std),
            "constants_byte_length": constants_byte_length,
            "constants": constant_offsets,
        },
    )
