# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-sequence JetMoE TensorRT bundle."""

import json
from pathlib import Path

from .config import PREFILL_CHUNK, read_config, read_json, tensor_shapes, unique_object
from .weights import load_weights


def validate_tokenizer(tokenizer: dict, vocab_size: int, bos_id: int, eos_id: int) -> None:
    """Require the SentencePiece-style BPE pipeline implemented by the runtime."""
    model = tokenizer.get("model")
    if (
        tokenizer.get("version") != "1.0"
        or any(
            tokenizer.get(field) is not None for field in ("padding", "truncation", "pre_tokenizer")
        )
        or not isinstance(model, dict)
        or model.get("type") != "BPE"
        or model.get("byte_fallback") is not True
        or model.get("unk_token") != "<unk>"
        or model.get("fuse_unk") is not True
        or model.get("ignore_merges", False) is not False
        or any(
            model.get(field) is not None
            for field in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("Unsupported JetMoE tokenizer pipeline")

    normalizer = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        ],
    }
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    processor = tokenizer.get("post_processor")
    if (
        tokenizer.get("normalizer") != normalizer
        or tokenizer.get("decoder") != decoder
        or not isinstance(processor, dict)
        or processor.get("type") != "TemplateProcessing"
        or processor.get("single")
        != [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]
        or processor.get("special_tokens") != {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}
    ):
        raise ValueError("Unsupported JetMoE tokenizer normalizer, decoder, or BOS template")

    special = ["<unk>", "<s>", "</s>"]
    expected_added = [
        {
            "id": token_id,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for token_id, token in enumerate(special)
    ]
    vocab = model.get("vocab")
    if (
        (bos_id, eos_id) != (1, 2)
        or tokenizer.get("added_tokens") != expected_added
        or not isinstance(vocab, dict)
        or len(vocab) != vocab_size
        or any(type(token_id) is not int for token_id in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
        or "" in vocab
        or any(vocab.get(token) != token_id for token_id, token in enumerate(special))
        or any(f"<0x{byte:02X}>" not in vocab for byte in range(256))
        or "▁" not in vocab
    ):
        raise ValueError("Invalid JetMoE tokenizer vocabulary")
    _validate_merges(model.get("merges"), vocab)


def _validate_merges(merges: object, vocab: dict[str, int]) -> None:
    if not isinstance(merges, list):
        raise ValueError("JetMoE BPE merges must be a list")
    if not merges:
        return
    string_form = isinstance(merges[0], str)
    seen = set()
    for item in merges:
        pair = item.split(" ") if string_form and isinstance(item, str) else item
        if (
            not isinstance(pair, list)
            or isinstance(item, str) != string_form
            or len(pair) != 2
            or any(not isinstance(token, str) or token not in vocab for token in pair)
            or pair[0] + pair[1] not in vocab
            or tuple(pair) in seen
        ):
            raise ValueError("Invalid or repeated JetMoE BPE merge")
        seen.add(tuple(pair))


def build(request, writer) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("jetmoe does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("jetmoe does not support max_prefill_tokens")
    if (
        request.task != "text_continuation"
        or request.backend != "trt"
        or request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            value is not None
            for value in (request.image_height, request.image_width, request.video_num_frames)
        )
    ):
        raise ValueError("JetMoE requires one BF16 TensorRT text sequence with a fixed KV profile")

    directory = Path(request.model_dir)
    cfg = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    generation = directory / "generation_config.json"
    if generation.is_file():
        eos = read_json(generation).get("eos_token_id", cfg.eos_token_id)
        if type(eos) is not int or eos != cfg.eos_token_id:
            raise ValueError("JetMoE generation and model EOS IDs disagree")
    tokenizer = directory / "tokenizer.json"
    with tokenizer.open("rb") as stream:
        tokenizer_bytes = stream.read((64 << 20) + 1)
    if not 0 < len(tokenizer_bytes) <= 64 << 20:
        raise ValueError("JetMoE tokenizer.json must be non-empty and at most 64 MiB")
    tokenizer_source = tokenizer_bytes.decode("utf-8")
    tokenizer_config = json.loads(tokenizer_source, object_pairs_hook=unique_object)
    if not isinstance(tokenizer_config, dict):
        raise ValueError("JetMoE tokenizer.json must contain a JSON object")
    validate_tokenizer(tokenizer_config, cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id)

    from tokenizers import Tokenizer

    Tokenizer.from_str(tokenizer_source)

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(cfg))
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The expert input projections are quantized from the BF16 checkpoint while the graph
        # is built, with the stored activation scales. Quantized weights are never stored.
        quant_ctx = make_quant_context(cfg, weights)
    plan = build_engine(cfg, weights, request.verbose, quant_ctx)
    writer.set_header(family="jetmoe", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": cfg.vocab_size,
            "layers": cfg.n_layers,
            "kv_heads": cfg.kv_n_heads,
            "head_dim": cfg.head_dim,
            "capacity": cfg.capacity,
            "chunk": min(PREFILL_CHUNK, cfg.capacity),
            "dtype": cfg.precision,
            "eos_token_ids": [cfg.eos_token_id],
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
