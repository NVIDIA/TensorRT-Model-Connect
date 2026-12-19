# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete DINOv3-backed DEIMv2 detector."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "image_to_boxes":
        raise ValueError("deimv2 supports image_to_boxes")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("deimv2 builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("deimv2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deimv2 does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("deimv2 builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("deimv2 builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None or request.max_sequence_length is not None:
        raise NotImplementedError("deimv2 accepts one image")
    if request.image_height not in (None, 640) or request.image_width not in (None, 640):
        raise NotImplementedError("deimv2 builds the 640x640 image profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "deimv2" or not config["use_focal_loss"]:
        raise ValueError("deimv2 requires the focal-loss DEIMv2 architecture")
    if (config["encoder_type"] != "hybrid" or config["encoder_fuse_op"] != "sum"
            or config["encoder_layers"] <= 0 or config["decoder_method"] != "default"):
        raise NotImplementedError("deimv2 implements the checkpoint's hybrid sum-fusion encoder")
    if (processor["size"] != {"height": 640, "width": 640} or processor["do_pad"]
            or not processor.get("do_resize", True)
            or processor.get("resample", 2) != 2
            or not processor.get("do_rescale", True)
            or processor.get("rescale_factor", 1 / 255) != 1 / 255
            or processor["image_mean"] != [0.485, 0.456, 0.406]
            or processor["image_std"] != [0.229, 0.224, 0.225] or not processor["do_normalize"]):
        raise NotImplementedError("deimv2 requires its published image preprocessing")
    from transformers import Deimv2ForObjectDetection
    from .graph import export_plan
    model = Deimv2ForObjectDetection.from_pretrained(directory, local_files_only=True,
        dtype="float32", attn_implementation="eager").eval()
    writer.set_header(family="deimv2", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="deimv2-") as temporary:
        writer.add_bytes("engine.plan", export_plan(model, Path(temporary), verbose=bool(request.verbose)))
    writer.add_json("runtime.json", {"num_queries": model.config.num_queries,
        "num_labels": model.config.num_labels})
