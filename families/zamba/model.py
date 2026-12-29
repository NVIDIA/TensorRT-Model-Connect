# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Zamba text continuation bundle."""

from pathlib import Path

from .config import Config, read_config, read_json, tensor_shapes
from .weights import load_weights


_METASPACE = "\u2581"


def _single_sequence_tokenizer(raw: dict) -> dict:
    """Remove options that are inoperative for one sequence with complete byte fallback."""
    padding = raw.get("padding")
    model = raw.get("model")
    if (
        padding
        == {
            "strategy": "BatchLongest",
            "direction": "Left",
            "pad_to_multiple_of": None,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "[PAD]",
        }
        and isinstance(model, dict)
        and isinstance(model.get("vocab"), dict)
        and model["vocab"].get("[PAD]") == 0
    ):
        raw = {**raw, "padding": None}
    if (
        isinstance(model, dict)
        and isinstance(model.get("vocab"), dict)
        and "<unk>" not in model["vocab"]
        and model.get("unk_token") == "<unk>"
        and model.get("byte_fallback") is True
    ):
        raw = {**raw, "model": {**model, "unk_token": None}}
    return raw


def _check_tokenizer_layout(tokenizer: dict, cfg: Config) -> None:
    if tokenizer.get("version") != "1.0":
        raise ValueError("Zamba tokenizer.json requires version='1.0'")
    for key in ("truncation", "padding", "pre_tokenizer"):
        if key not in tokenizer or tokenizer[key] is not None:
            raise ValueError(f"Zamba tokenizer.json requires {key}=None")

    expected_normalizer = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": _METASPACE},
            {"type": "Replace", "pattern": {"String": " "}, "content": _METASPACE},
        ],
    }
    if tokenizer.get("normalizer") != expected_normalizer:
        raise ValueError("Unsupported Zamba tokenizer normalizer layout")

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
        raise ValueError("Unsupported Zamba tokenizer decoder layout")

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
        raise ValueError("Unsupported Zamba tokenizer BPE model layout")

    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict)
        or not vocab
        or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("Zamba BPE vocabulary must have contiguous IDs starting at 0")
    for byte_value in range(256):
        if f"<0x{byte_value:02X}>" not in vocab:
            raise ValueError(f"Zamba BPE vocabulary missing byte token <0x{byte_value:02X}>")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Zamba BPE merges must be a list")
    seen_pairs: set[tuple[str, str]] = set()
    merge_format: str | None = None
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            if merge_format == "list":
                raise ValueError("Zamba BPE merges cannot mix string and pair formats")
            merge_format = "str"
            parts = entry.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Invalid Zamba BPE merge entry: {entry!r}")
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and all(isinstance(t, str) for t in entry):
            if merge_format == "str":
                raise ValueError("Zamba BPE merges cannot mix string and pair formats")
            merge_format = "list"
            left, right = entry[0], entry[1]
        else:
            raise ValueError("Invalid Zamba BPE merge entry")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"Zamba BPE merge references unknown token: {(left, right)!r}")
        if (left, right) in seen_pairs:
            raise ValueError(f"Duplicate Zamba BPE merge: {(left, right)!r}")
        seen_pairs.add((left, right))

    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(added_tokens, list):
        raise ValueError("Zamba tokenizer.json requires an added_tokens list")
    added_words: set[str] = set()
    next_id = len(vocab)
    all_tokens = dict(vocab)
    for item in added_tokens:
        if not isinstance(item, dict):
            raise ValueError("Invalid Zamba added_tokens entry")
        if any(
            item.get(flag) is not False
            for flag in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            raise ValueError("Unsupported Zamba added-token matching or normalization flags")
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
            raise ValueError("Invalid Zamba added token or noncontiguous added token ID")
        if word not in vocab:
            all_tokens[word] = token_id
            next_id += 1
        added_words.add(word)

    total_vocab = next_id
    if total_vocab > cfg.vocab:
        raise ValueError("Zamba tokenizer vocabulary exceeds checkpoint embedding rows")
    if cfg.bos >= total_vocab or cfg.eos >= total_vocab:
        raise ValueError("Zamba BOS/EOS token ID is outside the tokenizer vocabulary")

    post = tokenizer.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
        raise ValueError("Zamba tokenizer.json requires TemplateProcessing post_processor")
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
        raise ValueError("Unsupported Zamba TemplateProcessing single template")
    for entry_key, entry in (
        ("SpecialToken", single[0]["SpecialToken"]),
        ("Sequence", single[1]["Sequence"]),
    ):
        type_id = entry.get("type_id")
        if type(type_id) is not int or type_id < 0:
            raise ValueError(f"Unsupported Zamba TemplateProcessing {entry_key} type_id")
    bos_key = single[0]["SpecialToken"].get("id")
    bos_spec = specials.get(bos_key) if isinstance(bos_key, str) else None
    if (
        not isinstance(bos_spec, dict)
        or bos_spec.get("ids") != [cfg.bos]
        or bos_spec.get("tokens") != [bos_key]
        or all_tokens.get(bos_key) != cfg.bos
    ):
        raise ValueError("Zamba post_processor BOS token does not match config.bos_token_id")


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Zamba requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("zamba does not support dynamic_kv_cache")
    if (
        request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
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
        raise ValueError(
            "Zamba requires a single BF16 sequence with fixed KV and recurrent states "
            "and quantization none or fp8"
        )

    import json

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    max_tok_bytes = 64 << 20
    with (directory / "tokenizer.json").open("rb") as tok_file:
        tokenizer_bytes = tok_file.read(max_tok_bytes + 1)
    if len(tokenizer_bytes) == 0 or len(tokenizer_bytes) > max_tok_bytes:
        raise ValueError("Zamba tokenizer.json exceeds the 64 MiB bundle section limit")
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
    tokenizer_raw = _single_sequence_tokenizer(tokenizer_raw)
    _check_tokenizer_layout(tokenizer_raw, config)

    tokenizer_text = json.dumps(tokenizer_raw, ensure_ascii=False, separators=(",", ":"))
    tokenizer_bytes = tokenizer_text.encode("utf-8")
    tokenizer = Tokenizer.from_str(tokenizer_text)
    if max(tokenizer.get_vocab().values(), default=-1) >= config.vocab:
        raise ValueError("Zamba tokenizer IDs exceed the embedding vocabulary")
    if tokenizer.id_to_token(config.bos) is None or tokenizer.id_to_token(config.eos) is None:
        raise ValueError("Zamba BOS/EOS token is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    quant = None
    if request.quantization == "fp8":
        from .quantization import decoder_quantization

        quant = decoder_quantization(
            config, weights["model.final_layernorm.weight"], request.quantization
        )
    plan = build_engine(config, weights, request.verbose, quant)
    if len(plan) == 0 or len(plan) > (64 << 30):
        raise ValueError("Zamba engine.plan exceeds the 64 GiB bundle section limit")

    writer.set_header(family="zamba", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "layers": len(config.block_types),
            "hybrid_layers": len(config.hybrid_layer_ids),
            "kv_heads": config.heads,
            "head_dim": config.head_dim,
            "conv_dim": config.conv_dim,
            "d_conv": config.d_conv,
            "mamba_heads": config.mamba_heads,
            "mamba_headdim": config.mamba_head_dim,
            "d_state": config.d_state,
            "capacity": config.capacity,
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
