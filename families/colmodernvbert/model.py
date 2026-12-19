# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned publisher ONNX checkpoint into native retrieval components."""
import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_image_to_relevance":
        raise ValueError("colmodernvbert supports text_image_to_relevance")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("colmodernvbert builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("colmodernvbert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("colmodernvbert does not support max_prefill_tokens")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1 or request.max_batch_size != 1:
        raise NotImplementedError("colmodernvbert builds one document on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("colmodernvbert builds unquantized FP32")
    if (request.video_num_frames is not None or request.mtp_seq_len is not None
            or request.image_height is not None or request.image_width is not None):
        raise NotImplementedError("colmodernvbert accepts document relevance requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("colmodernvbert builds the 512-token text profile")
    directory=Path(request.model_dir)
    config=json.loads((directory/"config.json").read_text())
    if config.get("model_type")!="colmodernvbert" or config.get("architectures")!=["ColModernVBert"]:
        raise ValueError("colmodernvbert requires the publisher's ColModernVBert checkpoint")
    if (config["projection_dim"]!=128 or config["vision_config"]["image_size"]!=512
            or config["pixel_shuffle_factor"]!=4 or config["use_resampler"]):
        raise NotImplementedError("colmodernvbert requires the published 64-token image-tile topology")
    processor=json.loads((directory/"preprocessor_config.json").read_text())
    if (processor["size"]!={"longest_edge":2048} or processor["max_image_size"]!={"longest_edge":512}
            or processor["resample"]!=1 or processor["image_mean"]!=[0.5]*3
            or processor["image_std"]!=[0.5]*3 or not processor["do_image_splitting"]):
        raise NotImplementedError("colmodernvbert requires the publisher's Lanczos image processing")
    from tokenizers import Tokenizer
    import onnx
    from . import graph
    tokenizer=Tokenizer.from_file(str(directory/"tokenizer.json"))
    tokens=""
    for row in range(4):
        for col in range(4):
            tokens+="<fake_token_around_image>"+f"<row_{row+1}_col_{col+1}>"+"<image>"*64
        tokens+="\n"
    tokens+="\n<fake_token_around_image><global-img>"+"<image>"*64+"<fake_token_around_image>"
    document_ids=tokenizer.encode("<|begin_of_text|>User:"+tokens+"Describe the image.<end_of_utterance>\nAssistant:").ids
    if len(document_ids)!=1149:
        raise ValueError("colmodernvbert tokenizer disagrees with the published document profile")
    source=onnx.load(str(directory/"model_v2.onnx"))
    graph.lower_operators(source.graph)
    writer.set_header(family="colmodernvbert",task=request.task,backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="colmodernvbert-") as temporary:
        for mode in ("query","image"):
            writer.add_bytes(mode+".plan",graph.build_plan(source,mode,document_ids,
                Path(temporary)/mode,verbose=bool(request.verbose)))
    writer.add_bytes("tokenizer.json",tokenizer.to_str().encode())
    writer.add_json("runtime.json",{"document_tokens":len(document_ids),"max_query_length":512,
        "query_prefix":"","query_suffix":"<end_of_utterance>"*10})
