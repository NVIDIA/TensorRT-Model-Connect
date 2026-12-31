# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the protein and autoregressive language engines; fp16 bodies by default, FP32 engine inputs and outputs."""

import json
from pathlib import Path
import tempfile


# Precision of the two component engines; their inputs and outputs stay FP32.
PRECISIONS = ("fp16", "fp32")
# FP8 quantizes the language-model projections of the fp16 build (see quantization.py).
QUANTIZATIONS = ("fp8",)


def build(request, writer):
    if request.task != "protein_text_to_text":
        raise ValueError("evolla supports protein_text_to_text")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise NotImplementedError("evolla builds backend=trt with precision=fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("evolla does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("evolla builds one protein question on one GPU")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, *QUANTIZATIONS) or request.fp32_layers:
        raise NotImplementedError("evolla supports --quantization none or fp8")
    if quantization is not None and precision != "fp16":
        raise NotImplementedError("evolla FP8 builds with --precision fp16")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
    ):
        raise NotImplementedError("evolla accepts protein and text inputs")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("evolla builds the 512-token text profile")
    directory = Path(request.model_dir)
    if json.loads((directory / "config.json").read_text()).get("model_type") != "EvollaModel":
        raise ValueError("evolla requires the published EvollaModel checkpoint")
    import torch
    from transformers import EvollaForProteinText2Text, EvollaProcessor
    from . import graph

    dtype = torch.float16 if precision == "fp16" else torch.float32
    model, info = EvollaForProteinText2Text.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float32, output_loading_info=True
    )
    # The publisher retained an absolute-position table. The official rotary
    # SaProt encoder has no such parameter; all actual model weights must load.
    obsolete = "model.protein_encoder.model.embeddings.position_embeddings.weight"
    if (
        info["missing_keys"]
        or info["mismatched_keys"]
        or info["error_msgs"]
        or set(info["unexpected_keys"]) - {obsolete}
    ):
        raise ValueError("evolla checkpoint parameters do not match the official model")
    config = model.config
    protein = config.protein_encoder_config
    if (
        config.hidden_size != 4096
        or config.num_hidden_layers != 32
        or config.num_attention_heads != 32
        or config.num_key_value_heads != 8
        or config.vocab_size != 128256
        or config.resampler_num_latents != 64
        or protein.hidden_size != 1280
        or protein.num_hidden_layers != 33
        or protein.vocab_size != 446
        or protein.position_embedding_type != "rotary"
    ):
        raise NotImplementedError("evolla requires the published language and SaProt geometry")
    model.eval()
    model.set_attn_implementation("sdpa")
    if quantization is not None:
        from .quantization import quantize_model

        # The language-model projections are quantized from the original checkpoint with the
        # stored activation scales; FP8 weights are never stored.
        quantize_model(model)
    processor = EvollaProcessor.from_pretrained(directory, local_files_only=True)
    tokenizer = processor.tokenizer
    if model.generation_config.eos_token_id != 128009 or tokenizer.eos_token_id != 128009:
        raise ValueError("evolla checkpoint EOS metadata is inconsistent")
    marker = "PROMPT_PLACEHOLDER"
    formatted = tokenizer.apply_chat_template(
        [
            {
                "role": "system",
                "content": "You are an AI expert that can answer any questions about protein.",
            },
            {"role": "user", "content": marker},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    if formatted.count(marker) != 1:
        raise ValueError("evolla prompt template is malformed")
    prefix, suffix = formatted.split(marker)
    vocabulary = (directory / "protein_tokenizer/vocab.txt").read_text().splitlines()
    if len(vocabulary) != 446 or vocabulary[:5] != ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"]:
        raise ValueError("evolla protein vocabulary is inconsistent")
    writer.set_header(family="evolla", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="evolla-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "protein.plan",
            graph.export_plan(
                graph.ProteinGraph(model.model.protein_encoder),
                (torch.zeros(1, 256, dtype=torch.int32), torch.ones(1, 256, dtype=torch.int32)),
                ("protein_input_ids", "protein_attention_mask"),
                "protein_features",
                root / "protein",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "language.plan",
            graph.export_plan(
                graph.LanguageGraph(model, dtype),
                (torch.ones(1, 128, dtype=torch.int32), torch.zeros(1, 64, 4096)),
                ("input_ids", "protein_features"),
                "logits",
                root / "language",
                language=True,
                verbose=bool(request.verbose),
                detailed=quantization is not None,
            ),
        )
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    special = [entry for entry in backend["added_tokens"] if entry["special"]]
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "protein_tokens": 256,
            "protein_features": 64,
            "feature_width": 4096,
            "vocab_size": 128256,
            "max_sequence_length": 512,
            "max_initial_tokens": 384,
            "eos_token_id": 128009,
            "protein_vocabulary": vocabulary,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "control_strings": [entry["content"] for entry in special],
            "special_token_ids": [entry["id"] for entry in special],
        },
    )
