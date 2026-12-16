# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the checkpoint's text-probability map graph."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "image_to_semantic_segmentation":
        raise ValueError("pp_ocrv5_det supports image_to_semantic_segmentation")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("pp_ocrv5_det builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_ocrv5_det does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pp_ocrv5_det does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("pp_ocrv5_det builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("pp_ocrv5_det builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None or request.max_sequence_length is not None:
        raise NotImplementedError("pp_ocrv5_det accepts one image")
    if request.image_height not in (None, 960) or request.image_width not in (None, 960):
        raise NotImplementedError("pp_ocrv5_det builds the 960x960 image profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "pp_ocrv5_mobile_det":
        raise ValueError("pp_ocrv5_det requires the mobile detection architecture")
    if config.get("interpolate_mode") != "nearest" or len(config["layer_list_out_channels"]) != 4:
        raise NotImplementedError("pp_ocrv5_det requires four stages with nearest-neighbor fusion")
    if (processor.get("image_mean") != [0.406, 0.456, 0.485]
            or processor.get("image_std") != [0.225, 0.224, 0.229]
            or processor.get("limit_side_len") != 960
            or processor.get("rescale_factor") != 1 / 255):
        raise NotImplementedError("pp_ocrv5_det requires the published normalization")
    from transformers import PPOCRV5MobileDetForObjectDetection
    from .graph import export_plan
    model = PPOCRV5MobileDetForObjectDetection.from_pretrained(directory,
        local_files_only=True, dtype="float32").eval()
    writer.set_header(family="pp_ocrv5_det", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="pp-ocrv5-det-") as temporary:
        writer.add_bytes("engine.plan", export_plan(model, Path(temporary), verbose=bool(request.verbose)))
    writer.add_json("runtime.json", {"height": 960, "width": 960})
