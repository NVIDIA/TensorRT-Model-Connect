# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Nanbeige text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, Config, read_config, read_json, tensor_shapes
from .weights import load_weights


_METASPACE = "\u2581"


def _check_tokenizer_layout(tokenizer: dict, cfg: Config) -> None:
    if tokenizer.get("version") != "1.0":
        raise ValueError("Nanbeige tokenizer.json requires version='1.0'")
    for key in ("truncation", "padding", "normalizer"):
        if key not in tokenizer or tokenizer[key] is not None:
            raise ValueError(f"Nanbeige tokenizer.json requires {key}=None")

    expected_pre_tokenizer = {
        "type": "Metaspace",
        "replacement": _METASPACE,
        "prepend_scheme": "first",
        "split": False,
    }
    if tokenizer.get("pre_tokenizer") != expected_pre_tokenizer:
        raise ValueError("Unsupported Nanbeige tokenizer pre_tokenizer layout")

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
        raise ValueError("Unsupported Nanbeige tokenizer decoder layout")

    model = tokenizer.get("model")
    unk_token = model.get("unk_token") if isinstance(model, dict) else None
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or any(
            key not in model or model[key] is not None
            for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
        or "unk_token" not in model
        or (unk_token is not None and (not isinstance(unk_token, str) or not unk_token))
        or model.get("byte_fallback") is not True
        or type(model.get("fuse_unk")) is not bool
        or model.get("ignore_merges") is not False
    ):
        raise ValueError("Unsupported Nanbeige tokenizer BPE model layout")

    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict)
        or not vocab
        or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("Nanbeige BPE vocabulary must have contiguous IDs starting at 0")
    if unk_token is not None and unk_token not in vocab:
        raise ValueError(f"Nanbeige BPE unk_token {unk_token!r} is missing from vocab")
    for byte_value in range(256):
        if f"<0x{byte_value:02X}>" not in vocab:
            raise ValueError(f"Nanbeige BPE vocabulary missing byte token <0x{byte_value:02X}>")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Nanbeige BPE merges must be a list")
    seen_pairs: set[tuple[str, str]] = set()
    merge_format: str | None = None
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            if merge_format == "list":
                raise ValueError("Nanbeige BPE merges cannot mix string and pair formats")
            merge_format = "str"
            parts = entry.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Invalid Nanbeige BPE merge entry: {entry!r}")
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and all(isinstance(t, str) for t in entry):
            if merge_format == "str":
                raise ValueError("Nanbeige BPE merges cannot mix string and pair formats")
            merge_format = "list"
            left, right = entry[0], entry[1]
        else:
            raise ValueError("Invalid Nanbeige BPE merge entry")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"Nanbeige BPE merge references unknown token: {(left, right)!r}")
        if (left, right) in seen_pairs:
            raise ValueError(f"Duplicate Nanbeige BPE merge: {(left, right)!r}")
        seen_pairs.add((left, right))

    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(added_tokens, list):
        raise ValueError("Nanbeige tokenizer.json requires an added_tokens list")
    added_words: set[str] = set()
    next_id = len(vocab)
    all_tokens = dict(vocab)
    max_single_added = 256
    max_total_added = 1 << 20
    total_added_bytes = 0
    for item in added_tokens:
        if not isinstance(item, dict):
            raise ValueError("Invalid Nanbeige added_tokens entry")
        if any(item.get(flag) is not False for flag in ("single_word", "lstrip", "rstrip")):
            raise ValueError("Unsupported Nanbeige added-token matching flags")
        if type(item.get("normalized")) is not bool:
            raise ValueError("Nanbeige added-token normalized field must be a boolean")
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
            raise ValueError("Invalid Nanbeige added token or noncontiguous added token ID")
        word_bytes = len(word.encode("utf-8"))
        if word_bytes > max_single_added:
            raise ValueError("Nanbeige added token exceeds maximum byte length")
        total_added_bytes += word_bytes
        if total_added_bytes > max_total_added:
            raise ValueError("Nanbeige added_tokens exceed total byte budget")
        if word not in vocab:
            all_tokens[word] = token_id
            next_id += 1
        added_words.add(word)

    total_vocab = next_id
    if total_vocab > cfg.vocab:
        raise ValueError("Nanbeige tokenizer vocabulary exceeds checkpoint embedding rows")
    if cfg.bos >= total_vocab or cfg.eos >= total_vocab:
        raise ValueError("Nanbeige BOS/EOS token ID is outside the tokenizer vocabulary")

    post = tokenizer.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
        raise ValueError("Nanbeige tokenizer.json requires TemplateProcessing post_processor")
    single = post.get("single")
    specials = post.get("special_tokens")
    if (
        not isinstance(single, list)
        or len(single) != 2
        or not isinstance(single[0], dict)
        or list(single[0].keys()) != ["SpecialToken"]
        or not isinstance(single[0]["SpecialToken"], dict)
        or not isinstance(single[1], dict)
        or list(single[1].keys()) != ["Sequence"]
        or not isinstance(single[1]["Sequence"], dict)
        or single[1]["Sequence"].get("id") != "A"
        or not isinstance(specials, dict)
    ):
        raise ValueError("Unsupported Nanbeige TemplateProcessing single template")
    for spec_key, spec_val in specials.items():
        if (
            not isinstance(spec_key, str)
            or not isinstance(spec_val, dict)
            or spec_val.get("id") != spec_key
            or not isinstance(spec_val.get("ids"), list)
            or not isinstance(spec_val.get("tokens"), list)
            or not spec_val["ids"]
            or len(spec_val["ids"]) != len(spec_val["tokens"])
            or any(type(tid) is not int or not 0 <= tid < cfg.vocab for tid in spec_val["ids"])
            or any(not isinstance(t, str) for t in spec_val["tokens"])
        ):
            raise ValueError("Invalid Nanbeige TemplateProcessing special_tokens entry")

    def _check_template_piece(piece: object, label: str) -> None:
        if not isinstance(piece, dict) or len(piece) != 1:
            raise ValueError(f"Unsupported Nanbeige TemplateProcessing {label} entry")
        kind, entry = next(iter(piece.items()))
        if kind not in ("SpecialToken", "Sequence") or not isinstance(entry, dict):
            raise ValueError(f"Unsupported Nanbeige TemplateProcessing {label} entry")
        piece_id = entry.get("id")
        type_id = entry.get("type_id")
        if type(type_id) is not int or not 0 <= type_id <= 0xFFFFFFFF:
            raise ValueError(f"Unsupported Nanbeige TemplateProcessing {kind} type_id")
        if kind == "Sequence":
            if piece_id not in ("A", "B"):
                raise ValueError(
                    f"Unsupported Nanbeige TemplateProcessing Sequence id: {piece_id!r}"
                )
        elif not isinstance(piece_id, str) or piece_id not in specials:
            raise ValueError(f"Unknown Nanbeige TemplateProcessing SpecialToken id: {piece_id!r}")

    for piece in single:
        _check_template_piece(piece, "single")
    pair = post.get("pair")
    if pair is not None:
        if not isinstance(pair, list):
            raise ValueError("Unsupported Nanbeige TemplateProcessing pair template")
        for piece in pair:
            _check_template_piece(piece, "pair")
    bos_key = single[0]["SpecialToken"].get("id")
    bos_spec = specials.get(bos_key) if isinstance(bos_key, str) else None
    if (
        not isinstance(bos_spec, dict)
        or bos_spec.get("id") != bos_key
        or bos_spec.get("ids") != [cfg.bos]
        or bos_spec.get("tokens") != [bos_key]
        or all_tokens.get(bos_key) != cfg.bos
    ):
        raise ValueError("Nanbeige post_processor BOS token does not match config.bos_token_id")


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Nanbeige requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nanbeige does not support dynamic_kv_cache")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"Nanbeige quantization must be none or fp8, not {quantization!r}")
    if (
        request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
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
        raise ValueError("Nanbeige requires a single BF16 sequence with fixed KV cache")

    import json

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    max_tok_bytes = 64 << 20
    with (directory / "tokenizer.json").open("rb") as tok_file:
        tokenizer_bytes = tok_file.read(max_tok_bytes + 1)
    if len(tokenizer_bytes) == 0 or len(tokenizer_bytes) > max_tok_bytes:
        raise ValueError("Nanbeige tokenizer.json exceeds the 64 MiB bundle section limit")
    tokenizer_text = tokenizer_bytes.decode("utf-8")

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Repeated JSON key {key!r}")
            result[key] = value
        return result

    tokenizer_raw = json.loads(tokenizer_text, object_pairs_hook=unique_object)
    if not isinstance(tokenizer_raw, dict):
        raise ValueError("Expected JSON object in tokenizer.json")
    _check_tokenizer_layout(tokenizer_raw, config)

    tokenizer = Tokenizer.from_str(tokenizer_text)
    if max(tokenizer.get_vocab().values(), default=-1) >= config.vocab:
        raise ValueError("Nanbeige tokenizer IDs exceed the embedding vocabulary")
    if tokenizer.id_to_token(config.bos) is None or tokenizer.id_to_token(config.eos) is None:
        raise ValueError("Nanbeige BOS/EOS token is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(config, weights["model.norm.weight"], quantization)
    plan = build_engine(config, weights, request.verbose, quant)
    if len(plan) == 0 or len(plan) > (64 << 30):
        raise ValueError("Nanbeige engine.plan exceeds the 64 GiB bundle section limit")

    writer.set_header(family="nanbeige", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "kv_layers": config.kv_layers,
            "kv_heads": config.kv_heads,
            "head_dim": config.head_dim,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
