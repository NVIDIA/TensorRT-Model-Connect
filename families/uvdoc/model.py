# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the UVDoc mesh predictor and native rectification metadata."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "images_text_to_image_edit":
        raise ValueError("uvdoc supports images_text_to_image_edit")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("uvdoc builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("uvdoc does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("uvdoc does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("uvdoc builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("uvdoc builds unquantized FP32")
    if request.video_num_frames is not None or request.mtp_seq_len is not None or request.max_sequence_length is not None:
        raise NotImplementedError("uvdoc accepts one document image")
    if request.image_height not in (None, 712) or request.image_width not in (None, 488):
        raise NotImplementedError("uvdoc builds the checkpoint's 712x488 mesh-prediction profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "uvdoc":
        raise ValueError("uvdoc requires the UVDoc architecture")
    if (processor["size"] != {"height": 712, "width": 488} or processor.get("do_rescale") is not True
            or processor.get("do_resize") is not True or processor.get("do_normalize", False)
            or processor.get("rescale_factor", 1 / 255) != 1 / 255):
        raise NotImplementedError("uvdoc requires its published image preprocessing")
    from transformers import UVDocModel
    from .graph import export_plan
    model = UVDocModel.from_pretrained(directory, local_files_only=True, dtype="float32").eval()
    writer.set_header(family="uvdoc", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="uvdoc-") as temporary:
        plan, height, width = export_plan(model, Path(temporary), verbose=bool(request.verbose))
        writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", {"grid_height": height, "grid_width": width})
