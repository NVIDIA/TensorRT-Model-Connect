# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one stateless trajectory prediction engine."""
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "trajectory_to_control_predictions":
        raise ValueError("decision_transformer supports trajectory_to_control_predictions")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("decision_transformer builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("decision_transformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("decision_transformer does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("decision_transformer builds one trajectory on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("decision_transformer builds unquantized FP32")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("decision_transformer accepts trajectories only")
    steps = 20 if request.max_sequence_length is None else request.max_sequence_length
    if steps <= 0:
        raise ValueError("decision_transformer context must be positive")
    import torch
    from transformers import DecisionTransformerModel
    from .graph import TrajectoryGraph, export_plan

    model = DecisionTransformerModel.from_pretrained(Path(request.model_dir), local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager").eval()
    if steps * 3 > model.config.n_positions:
        raise ValueError("decision_transformer context exceeds the checkpoint's token capacity")
    if model.config.state_dim <= 0 or model.config.act_dim <= 0 or model.config.max_ep_len <= 0:
        raise ValueError("decision_transformer checkpoint dimensions must be positive")
    writer.set_header(family="decision_transformer", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="decision-transformer-") as temporary:
        writer.add_bytes("engine.plan", export_plan(TrajectoryGraph(model), steps,
            Path(temporary), verbose=bool(request.verbose)))
    writer.add_json("runtime.json", {"context_length": steps, "state_dim": model.config.state_dim,
        "action_dim": model.config.act_dim, "max_ep_len": model.config.max_ep_len})
