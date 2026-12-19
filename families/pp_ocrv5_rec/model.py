# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete PP-OCRv5 server recognition graph and its character vocabulary."""
import json
import math
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "images_text_to_text":
        raise ValueError("pp_ocrv5_rec supports images_text_to_text")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("pp_ocrv5_rec builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_ocrv5_rec does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pp_ocrv5_rec does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("pp_ocrv5_rec builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("pp_ocrv5_rec builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None or request.max_sequence_length is not None:
        raise NotImplementedError("pp_ocrv5_rec takes one image without language generation settings")
    if request.image_height not in (None, 48) or request.image_width not in (None, 320):
        raise NotImplementedError("pp_ocrv5_rec builds the 48x320 recognition profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "pp_ocrv5_server_rec":
        raise ValueError("pp_ocrv5_rec requires the PP-OCRv5 server recognition architecture")
    characters = processor["character_list"]
    if len(characters) != config["head_out_channels"] or not all(isinstance(c, str) for c in characters):
        raise ValueError("pp_ocrv5_rec character vocabulary does not match its head")
    if (processor["size"] != {"height": 48, "width": 320}
            or processor["pad_size"] != {"height": 48, "width": 320}
            or processor.get("resample", 2) != 2
            or processor.get("image_mean", [0.5] * 3) != [0.5] * 3
            or processor.get("image_std", [0.5] * 3) != [0.5] * 3
            or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
            or any(processor.get(key) is not True for key in
                   ("do_resize", "do_rescale", "do_convert_rgb", "do_normalize", "do_pad"))):
        raise NotImplementedError("pp_ocrv5_rec requires the published image preprocessing")
    from transformers import PPOCRV5ServerRecForTextRecognition
    from .graph import export_plan
    model = PPOCRV5ServerRecForTextRecognition.from_pretrained(directory,
        local_files_only=True, dtype="float32").eval()
    writer.set_header(family="pp_ocrv5_rec", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="pp-ocrv5-rec-") as temporary:
        plan, sequence_length = export_plan(model, Path(temporary), verbose=bool(request.verbose))
        writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", {"height": 48, "width": 320,
        "sequence_length": sequence_length, "characters": characters})
