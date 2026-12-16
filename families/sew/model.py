# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one second of normalized PCM through the complete SEW encoder."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "audio_to_frame_features":
        raise ValueError("sew supports audio_to_frame_features")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("sew builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("sew does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("sew does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("sew builds one audio clip on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("sew builds unquantized FP32")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("sew accepts PCM audio")
    if request.max_sequence_length not in (None, 16000):
        raise NotImplementedError("sew builds the 16000-sample profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "sew" or config.get("architectures") != ["SEWModel"]:
        raise ValueError("sew requires the headless SEWModel speech encoder")
    if processor["sampling_rate"] != 16000 or not processor["do_normalize"]:
        raise NotImplementedError("sew requires the published normalized 16 kHz PCM frontend")
    from transformers import SEWModel
    from .graph import export_plan
    model = SEWModel.from_pretrained(directory, local_files_only=True,
        torch_dtype="float32", attn_implementation="eager").eval()
    jump, receptive_field = 1, 1
    for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive_field += (kernel - 1) * jump
        jump *= stride
    writer.set_header(family="sew", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="sew-") as temporary:
        plan, frames, width = export_plan(model, Path(temporary), verbose=bool(request.verbose))
        writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", {"input_samples": 16000, "sample_rate": 16000,
        "frames": frames, "width": width, "frame_stride_samples": jump,
        "first_frame_center_samples": (receptive_field - 1) / 2})
