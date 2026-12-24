# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete image and text late-interaction path."""
import json
from pathlib import Path
import tempfile

# Work types; the engine inputs and outputs stay float32.
_WORK_TYPES = {"fp16": "float16", "fp32": "float32"}


def build(request, writer):
    if request.task != "text_image_to_relevance":
        raise ValueError("colpali supports text_image_to_relevance")
    if request.backend != "trt" or request.precision not in _WORK_TYPES:
        raise NotImplementedError("colpali builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("colpali does not support dynamic_kv_cache")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("colpali builds one document on one GPU")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("colpali supports quantization fp8 or none")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("colpali FP8 builds with precision fp16")
    if request.fp32_layers:
        raise NotImplementedError("colpali does not support mixed-precision layers")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("colpali accepts document relevance requests")
    if request.max_sequence_length not in (None, 50):
        raise NotImplementedError("colpali builds the 50-token text profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    if config.get("architectures") != ["ColPaliForRetrieval"]:
        raise ValueError("colpali requires ColPaliForRetrieval")
    import torch
    from PIL import Image
    from transformers import ColPaliForRetrieval, ColPaliProcessor
    from . import graph
    from .quantization import quantize_model
    model = ColPaliForRetrieval.from_pretrained(directory, local_files_only=True,
        dtype=torch.float32, attn_implementation="eager").eval()
    model = model.to(getattr(torch, _WORK_TYPES[request.precision]))
    quantized = request.quantization == "fp8"
    if quantized:
        # The language-model projections are quantized from the original checkpoint with the
        # stored activation scales; FP8 weights are never stored.
        quantize_model(model)
    processor = ColPaliProcessor.from_pretrained(directory, local_files_only=True)
    cfg = model.config
    vlm = cfg.vlm_config
    if (cfg.embedding_dim != 128 or vlm.image_token_id != 257152
            or vlm.text_config.hidden_size != 2048 or vlm.vision_config.image_size != 448
            or processor.image_seq_length != 1024):
        raise NotImplementedError("colpali requires the published 448-pixel PaliGemma profile")
    document = processor.process_images(Image.new("RGB", (448, 448)), return_tensors="pt")
    document_ids = document.input_ids[0].tolist()
    if document_ids[:1024] != [vlm.image_token_id] * 1024:
        raise ValueError("colpali requires the published 1024-token image prefix")
    if max(map(len, processor.tokenizer.get_vocab())) > 31:
        raise ValueError("colpali tokenizer exceeds the published token character limit")
    writer.set_header(family="colpali", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="colpali-") as temporary:
        root = Path(temporary)
        writer.add_bytes("vision.plan", graph.export_plan(graph.VisionGraph(model.vlm.model),
            (torch.zeros((1, 3, 448, 448)),), ("pixel_values",), "image_features", root / "vision",
            verbose=bool(request.verbose), detailed=quantized))
        writer.add_bytes("embedding.plan", graph.export_plan(graph.EmbeddingGraph(model),
            (torch.ones((1, 32), dtype=torch.int32), torch.zeros((1, 1024, 2048))),
            ("input_ids", "image_features"), "features", root / "embedding",
            max_length=len(document_ids), verbose=bool(request.verbose), detailed=quantized))
    writer.add_bytes("tokenizer.json", processor.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json("runtime.json", {"document_ids": document_ids, "image_size": 448,
        "feature_dim": 128, "hidden_size": 2048, "image_tokens": 1024, "max_query_length": 50,
        "query_prefix": processor.tokenizer.bos_token + "Query: ",
        "query_suffix": processor.query_augmentation_token * 10 + "\n"})
