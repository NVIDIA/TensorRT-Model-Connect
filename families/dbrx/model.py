# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU DBRX text continuation bundle."""

import json
from pathlib import Path

from .config import PREFILL_CHUNK, read_config, read_json, tensor_shapes, unique_object
from .weights import load_weights


MAX_TOKENIZER_BYTES = 64 << 20


def _check_tokenizer_layout(tokenizer: dict) -> None:
    if tokenizer.get("version") != "1.0":
        raise ValueError("Unsupported DBRX tokenizer version")
    for key in ("truncation", "padding", "normalizer", "post_processor"):
        if key not in tokenizer or tokenizer[key] is not None:
            raise ValueError(f"Unsupported DBRX tokenizer field {key}")
    model = tokenizer.get("model")
    pre_tokenizer = tokenizer.get("pre_tokenizer")
    decoder = tokenizer.get("decoder")
    added_tokens = tokenizer.get("added_tokens")
    if (
        not isinstance(model, dict)
        or not isinstance(pre_tokenizer, dict)
        or not isinstance(decoder, dict)
        or not isinstance(added_tokens, list)
    ):
        raise ValueError("Unsupported DBRX tokenizer structure")
    pretokenizers = pre_tokenizer.get("pretokenizers")
    if not isinstance(pretokenizers, list) or len(pretokenizers) != 2:
        raise ValueError("DBRX requires a two-stage Sequence pre_tokenizer")
    split, bytelevel = pretokenizers
    if not isinstance(split, dict) or not isinstance(bytelevel, dict):
        raise ValueError("DBRX pre_tokenizer stages must be objects")
    pattern = split.get("pattern")
    if (
        model.get("type") != "BPE"
        or any(key not in model or model[key] is not None for key in ("dropout", "unk_token"))
        or any(
            key not in model or model[key] not in (None, "")
            for key in ("end_of_word_suffix", "continuing_subword_prefix")
        )
        or any(
            key not in model or model[key] is not False
            for key in ("byte_fallback", "fuse_unk", "ignore_merges")
        )
        or pre_tokenizer.get("type") != "Sequence"
        or split.get("type") != "Split"
        or split.get("behavior") != "Removed"
        or split.get("invert") is not True
        or not isinstance(pattern, dict)
        or not isinstance(pattern.get("Regex"), str)
        or not pattern["Regex"]
        or bytelevel.get("type") != "ByteLevel"
        or bytelevel.get("add_prefix_space") is not False
        or bytelevel.get("use_regex") is not False
        or type(bytelevel.get("trim_offsets")) is not bool
        or decoder.get("type") != "ByteLevel"
        or any(
            key not in decoder or type(decoder[key]) is not bool
            for key in ("add_prefix_space", "trim_offsets", "use_regex")
        )
    ):
        raise ValueError("Unsupported DBRX tokenizer layout")

    for item in added_tokens:
        if not isinstance(item, dict) or any(
            flag not in item or item[flag] is not False
            for flag in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            raise ValueError("Unsupported DBRX added-token normalization or matching flags")

    vocab = model.get("vocab")
    byte_points = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    byte_points.update(range(256, 512 - len(byte_points)))
    if (
        not isinstance(vocab, dict)
        or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
        or any(chr(point) not in vocab for point in byte_points)
    ):
        raise ValueError("DBRX BPE vocabulary must cover all bytes with contiguous IDs")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("DBRX BPE merges must be a list of token pairs")
    seen = set()
    for pair in merges:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(token, str) or token not in vocab for token in pair)
            or "".join(pair) not in vocab
            or tuple(pair) in seen
        ):
            raise ValueError("Invalid or repeated DBRX BPE merge")
        seen.add(tuple(pair))

    added_words = set()
    next_id = len(vocab)
    for item in added_tokens:
        word = item.get("content")
        token_id = item.get("id")
        if (
            not isinstance(word, str)
            or not word
            or word in added_words
            or type(token_id) is not int
            or type(item.get("special")) is not bool
            or token_id != vocab.get(word, next_id)
        ):
            raise ValueError("Invalid DBRX added token or noncontiguous added token ID")
        if word not in vocab:
            next_id += 1
        added_words.add(word)


def _tokenizer_eos_id(directory: Path, tokenizer) -> int | None:
    tok_cfg_path = directory / "tokenizer_config.json"
    if not tok_cfg_path.is_file():
        return None
    tok_cfg = read_json(tok_cfg_path)
    eos_token = tok_cfg.get("eos_token")
    if eos_token is None:
        return None
    if isinstance(eos_token, dict):
        eos_token = eos_token.get("content")
    if not isinstance(eos_token, str) or not eos_token:
        raise ValueError("Invalid DBRX tokenizer_config.json eos_token")
    token_id = tokenizer.token_to_id(eos_token)
    if token_id is None:
        raise ValueError("DBRX tokenizer_config.json eos_token is absent from tokenizer.json")
    return int(token_id)


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("DBRX requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("dbrx does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dbrx does not support max_prefill_tokens")
    if (
        request.precision not in ("bf16", "fp32")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
            )
        )
    ):
        raise ValueError("DBRX requires a single BF16 or FP32 sequence with a fixed KV profile")

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    tokenizer_path = directory / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ValueError("DBRX checkpoint requires tokenizer.json")
    if not 0 < tokenizer_path.stat().st_size <= MAX_TOKENIZER_BYTES:
        raise ValueError("DBRX tokenizer.json must be non-empty and at most 64 MiB")
    tokenizer_bytes = tokenizer_path.read_bytes()
    if not 0 < len(tokenizer_bytes) <= MAX_TOKENIZER_BYTES:
        raise ValueError("DBRX tokenizer.json must be non-empty and at most 64 MiB")
    tokenizer_text = tokenizer_bytes.decode("utf-8")
    tokenizer_json = json.loads(tokenizer_text, object_pairs_hook=unique_object)
    if not isinstance(tokenizer_json, dict):
        raise ValueError("tokenizer.json must contain a JSON object")
    _check_tokenizer_layout(tokenizer_json)
    tokenizer = Tokenizer.from_str(tokenizer_text)

    gen_cfg_path = directory / "generation_config.json"
    generation_config = read_json(gen_cfg_path) if gen_cfg_path.is_file() else None
    config = read_config(
        read_json(directory / "config.json"),
        request.max_sequence_length,
        precision=request.precision,
        generation_config=generation_config,
        tokenizer_eos_id=lambda: _tokenizer_eos_id(directory, tokenizer),
    )
    if max(tokenizer.get_vocab().values(), default=-1) >= config.vocab_size:
        raise ValueError("DBRX tokenizer IDs exceed the embedding vocabulary")
    for eos_id in config.eos_token_ids:
        if tokenizer.id_to_token(eos_id) is None:
            raise ValueError(f"DBRX EOS token ID {eos_id} is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    plan = build_engine(config, weights, request.verbose)
    writer.set_header(family="dbrx", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab_size,
            "layers": config.n_layers,
            "kv_heads": config.kv_n_heads,
            "head_dim": config.head_dim,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "dtype": config.precision,
            "eos_token_ids": list(config.eos_token_ids),
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
