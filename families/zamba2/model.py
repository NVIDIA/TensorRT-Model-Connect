# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Zamba2 text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, Config, read_config, read_json, tensor_shapes
from .weights import load_weights


_METASPACE = "\u2581"


def _check_tokenizer_layout(tokenizer: dict, cfg: Config) -> None:
    if tokenizer.get("version") != "1.0":
        raise ValueError("Zamba2 tokenizer.json requires version='1.0'")
    for key in ("truncation", "padding", "pre_tokenizer"):
        if key not in tokenizer or tokenizer[key] is not None:
            raise ValueError(f"Zamba2 tokenizer.json requires {key}=None")

    expected_normalizer = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": _METASPACE},
            {"type": "Replace", "pattern": {"String": " "}, "content": _METASPACE},
        ],
    }
    if tokenizer.get("normalizer") != expected_normalizer:
        raise ValueError("Unsupported Zamba2 tokenizer normalizer layout")

    expected_decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": _METASPACE}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    if tokenizer.get("decoder") != expected_decoder:
        raise ValueError("Unsupported Zamba2 tokenizer decoder layout")

    model = tokenizer.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or any(
            key not in model or model[key] is not None
            for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        )
        or model.get("byte_fallback") is not True
        or model.get("fuse_unk") is not True
        or model.get("ignore_merges") is not False
    ):
        raise ValueError("Unsupported Zamba2 tokenizer BPE model layout")

    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict)
        or not vocab
        or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("Zamba2 BPE vocabulary must have contiguous IDs starting at 0")
    for byte_value in range(256):
        if f"<0x{byte_value:02X}>" not in vocab:
            raise ValueError(f"Zamba2 BPE vocabulary missing byte token <0x{byte_value:02X}>")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Zamba2 BPE merges must be a list")
    seen_pairs: set[tuple[str, str]] = set()
    merge_format: str | None = None
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            if merge_format == "list":
                raise ValueError("Zamba2 BPE merges cannot mix string and pair formats")
            merge_format = "str"
            parts = entry.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Invalid Zamba2 BPE merge entry: {entry!r}")
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and all(isinstance(t, str) for t in entry):
            if merge_format == "str":
                raise ValueError("Zamba2 BPE merges cannot mix string and pair formats")
            merge_format = "list"
            left, right = entry[0], entry[1]
        else:
            raise ValueError("Invalid Zamba2 BPE merge entry")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"Zamba2 BPE merge references unknown token: {(left, right)!r}")
        if (left, right) in seen_pairs:
            raise ValueError(f"Duplicate Zamba2 BPE merge: {(left, right)!r}")
        seen_pairs.add((left, right))

    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(added_tokens, list):
        raise ValueError("Zamba2 tokenizer.json requires an added_tokens list")
    added_words: set[str] = set()
    next_id = len(vocab)
    all_tokens = dict(vocab)
    for item in added_tokens:
        if not isinstance(item, dict):
            raise ValueError("Invalid Zamba2 added_tokens entry")
        if any(
            item.get(flag) is not False
            for flag in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            raise ValueError("Unsupported Zamba2 added-token matching or normalization flags")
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
            raise ValueError("Invalid Zamba2 added token or noncontiguous added token ID")
        if word not in vocab:
            all_tokens[word] = token_id
            next_id += 1
        added_words.add(word)

    total_vocab = next_id
    if total_vocab > cfg.vocab:
        raise ValueError("Zamba2 tokenizer vocabulary exceeds checkpoint embedding rows")
    if cfg.bos >= total_vocab or cfg.eos >= total_vocab:
        raise ValueError("Zamba2 BOS/EOS token ID is outside the tokenizer vocabulary")

    post = tokenizer.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
        raise ValueError("Zamba2 tokenizer.json requires TemplateProcessing post_processor")
    single = post.get("single")
    specials = post.get("special_tokens")
    if (
        not isinstance(single, list)
        or len(single) != 2
        or not isinstance(single[0], dict)
        or list(single[0].keys()) != ["SpecialToken"]
        or not isinstance(single[1], dict)
        or list(single[1].keys()) != ["Sequence"]
        or not isinstance(specials, dict)
    ):
        raise ValueError("Unsupported Zamba2 TemplateProcessing single template")
    bos_key = single[0]["SpecialToken"].get("id")
    bos_spec = specials.get(bos_key) if isinstance(bos_key, str) else None
    if (
        not isinstance(bos_spec, dict)
        or bos_spec.get("ids") != [cfg.bos]
        or all_tokens.get(bos_key) != cfg.bos
    ):
        raise ValueError("Zamba2 post_processor BOS token does not match config.bos_token_id")


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Zamba2 requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("zamba2 does not support dynamic_kv_cache")
    if (
        request.precision != "bf16"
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
        raise ValueError("Zamba2 requires a single BF16 sequence with fixed KV and Mamba-2 states")

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    tokenizer_raw = read_json(directory / "tokenizer.json")
    _check_tokenizer_layout(tokenizer_raw, config)

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if max(tokenizer.get_vocab().values(), default=-1) >= config.vocab:
        raise ValueError("Zamba2 tokenizer IDs exceed the embedding vocabulary")
    if tokenizer.id_to_token(config.bos) is None or tokenizer.id_to_token(config.eos) is None:
        raise ValueError("Zamba2 BOS/EOS token is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    plan = build_engine(config, weights, request.verbose)
    tokenizer_bytes = (directory / "tokenizer.json").read_bytes()
    if len(tokenizer_bytes) == 0 or len(tokenizer_bytes) > (64 << 20):
        raise ValueError("Zamba2 tokenizer.json exceeds the 64 MiB bundle section limit")
    if len(plan) == 0 or len(plan) > (64 << 30):
        raise ValueError("Zamba2 engine.plan exceeds the 64 GiB bundle section limit")

    writer.set_header(family="zamba2", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "layers": config.layers,
            "hybrid_layers": config.num_hybrid_layers,
            "kv_heads": config.kv_heads,
            "head_dim": config.head_dim,
            "conv_dim": config.conv_dim,
            "d_conv": config.mamba_d_conv,
            "mamba_heads": config.n_mamba_heads,
            "mamba_headdim": config.mamba_headdim,
            "d_state": config.mamba_d_state,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
