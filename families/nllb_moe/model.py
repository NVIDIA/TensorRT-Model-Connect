# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU FP32 NLLB-MoE bundle."""

from pathlib import Path

from .checkpoint import Config, Weights, load_json, load_weight_index


def stage_ranges(stack):
    """End a stage at each sparse layer to bound per-build weight copies."""
    start = 0
    for index in [*stack.sparse_layers, stack.depth - 1]:
        end = index + 1
        if start < end:
            yield start, end
            start = end


def build(request, writer):
    if request.task != "text_encoder_decoder_hidden_states" or request.backend != "trt":
        raise ValueError("NLLB-MoE supports text_encoder_decoder_hidden_states on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise ValueError("NLLB-MoE supports unquantized FP32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.graph_transform is not None
    ):
        raise ValueError("NLLB-MoE requires batch one with a single-device static build")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nllb_moe does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("nllb_moe does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("NLLB-MoE does not support image, video, or precision override options")
    root = Path(request.model_dir)
    config = Config.from_dict(load_json(root / "config.json"), request.max_sequence_length)
    weight_index = load_weight_index(root)

    from .graph import build_stage

    writer.set_header(family="nllb_moe", task=request.task, backend=request.backend)
    runtime = {
        "width": config.width,
        "vocab_size": config.vocab_size,
        "pad_id": config.pad_id,
        "max_sequence_length": config.max_sequence_length,
    }
    for name in ("encoder", "decoder"):
        stack = getattr(config, name)
        stages = []
        for index, (start, end) in enumerate(stage_ranges(stack)):
            section = f"{name}-{index}.plan"
            plan = build_stage(
                config, name, start, end, Weights(root, weight_index), verbose=request.verbose
            )
            writer.add_bytes(section, memoryview(plan))
            del plan
            stages.append(
                {
                    "section": section,
                    "needs_router_mask": config.mask_expert_padding
                    and end - 1 in stack.sparse_layers,
                }
            )
        runtime[name] = stages
    writer.add_json("runtime.json", runtime)
