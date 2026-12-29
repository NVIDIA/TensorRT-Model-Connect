# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile RAG-sequence's complete provided-context generation path."""

import json
from pathlib import Path
import tempfile

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe

_PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    if request.task != "context_question_answering":
        raise ValueError("rag supports context_question_answering")
    if request.backend != "trt" or request.precision not in _PRECISIONS:
        raise NotImplementedError("rag builds backend=trt with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("rag does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("rag builds for one question and context on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("rag builds are unquantized")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
    ):
        raise NotImplementedError("rag accepts context question answering requests")
    if request.max_sequence_length not in (None, 300):
        raise NotImplementedError("rag builds a 300-token combined source profile")
    directory = Path(request.model_dir)
    original = json.loads((directory / "config.json").read_text())
    if describe(ModelMetadata(config=original, model_index={})) is None:
        raise ValueError("rag requires RagSequenceForGeneration")
    import torch
    from transformers import RagConfig, RagSequenceForGeneration, RagTokenizer
    from . import graph

    config = RagConfig.from_pretrained(directory, local_files_only=True)
    config.n_docs = 1
    model = RagSequenceForGeneration.from_pretrained(
        directory, config=config, local_files_only=True, dtype=torch.float32
    ).eval()
    generator = model.rag.generator
    generator.set_attn_implementation("eager")
    if (
        config.max_combined_length != 300
        or generator.config.d_model != 1024
        or generator.config.vocab_size != 50265
        or generator.config.encoder_layers != 12
        or generator.config.decoder_layers != 12
    ):
        raise NotImplementedError(
            "rag requires the published BART-large source and decoder profiles"
        )
    tokenizer = RagTokenizer.from_pretrained(
        directory, config=config, local_files_only=True
    ).generator
    forced_eos = generator.generation_config.forced_eos_token_id
    if isinstance(forced_eos, list):
        if len(forced_eos) != 1:
            raise NotImplementedError("rag requires one forced EOS token")
        forced_eos = forced_eos[0]
    if request.precision == "fp16":
        # Exporting the FP16 modules needs CUDA kernels; the engine I/O stays FP32.
        if not torch.cuda.is_available():
            raise RuntimeError("rag FP16 builds need a CUDA device to export the modules")
        dtype, device = torch.float16, torch.device("cuda")
    else:
        dtype, device = torch.float32, torch.device("cpu")
    generator = generator.to(device=device, dtype=dtype)
    writer.set_header(family="rag", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="rag-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "encoder.plan",
            graph.export_plan(
                graph.EncoderGraph(generator),
                (
                    torch.zeros((1, 300), dtype=torch.int32, device=device),
                    torch.ones((1, 300), dtype=torch.int32, device=device),
                ),
                ("input_ids", "attention_mask"),
                "encoder_hidden",
                root / "encoder",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                graph.DecoderGraph(generator),
                (
                    torch.zeros((1, 8), dtype=torch.int32, device=device),
                    torch.zeros((1, 300, 1024), device=device),
                    torch.ones((1, 300), dtype=torch.int32, device=device),
                ),
                ("decoder_ids", "encoder_hidden", "attention_mask"),
                "logits",
                root / "decoder",
                verbose=bool(request.verbose),
                decoder=True,
            ),
        )
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "source_length": 300,
            "hidden_size": 1024,
            "vocab_size": 50265,
            "decoder_start_token_id": generator.config.decoder_start_token_id,
            "eos_token_id": generator.config.eos_token_id,
            "pad_token_id": generator.config.pad_token_id,
            "forced_bos_token_id": generator.generation_config.forced_bos_token_id,
            "forced_eos_token_id": forced_eos,
            "prefix": generator.config.prefix or "",
            "title_sep": config.title_sep,
            "doc_sep": config.doc_sep,
        },
    )
