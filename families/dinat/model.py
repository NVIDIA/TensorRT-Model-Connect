# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load all published DiNAT weights into a portable FP32 TensorRT graph."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "image_to_class_scores":
        raise ValueError("dinat supports image_to_class_scores")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("dinat builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("dinat does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dinat does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("dinat builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("dinat builds unquantized FP32")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("dinat accepts image classification requests")
    if request.max_sequence_length is not None:
        raise NotImplementedError("dinat does not use a text sequence profile")
    directory=Path(request.model_dir)
    config=json.loads((directory/"config.json").read_text())
    if config.get("architectures") != ["DinatForImageClassification"]:
        raise ValueError("dinat requires DinatForImageClassification")
    if (config["depths"] != [3,4,18,5] or config["embed_dim"]!=64
            or config["num_heads"] != [2,4,8,16] or config["patch_size"]!=4
            or config["kernel_size"]!=7 or config["hidden_act"]!="gelu"
            or config["layer_scale_init_value"]!=0 or not config["qkv_bias"]
            or config["num_channels"]!=3 or config["mlp_ratio"]!=3):
        raise NotImplementedError("dinat requires the published tiny classification topology")
    import torch
    from . import graph
    weights=torch.load(directory/"pytorch_model.bin",map_location="cpu",weights_only=True)
    if not isinstance(weights,dict) or not all(isinstance(value,torch.Tensor) for value in weights.values()):
        raise ValueError("dinat requires a tensor-only checkpoint")
    labels=[config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    if len(labels)!=1000:
        raise NotImplementedError("dinat requires the published 1000-class vocabulary")
    writer.set_header(family="dinat",task=request.task,backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="dinat-") as temporary:
        writer.add_bytes("model.plan",graph.export_plan(graph.ClassificationGraph(config,weights),
            Path(temporary),verbose=bool(request.verbose)))
    processor=json.loads((directory/"preprocessor_config.json").read_text())
    if processor["size"]!=224 or processor["resample"]!=3 or not processor["do_resize"] or not processor["do_normalize"]:
        raise NotImplementedError("dinat requires bicubic 224-pixel image preprocessing")
    writer.add_json("runtime.json",{"input_image_h":224,"input_image_w":224,
        "image_mean":processor["image_mean"],"image_std":processor["image_std"],"resample":3,
        "num_classes":1000,"labels":labels,"vocabulary_id":"shi-labs/dinat-tiny-in1k-224"})
