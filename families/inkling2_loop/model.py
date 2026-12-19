# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 Loop bundle builder entry point."""

from __future__ import annotations

import math
from pathlib import Path
import re

from .checkpoint import SafetensorsCheckpoint
from .config import (
    Inkling2LoopConfig,
    load_json_strict,
    load_json_strict_bytes,
    resolve_contained_checkpoint_file,
)
from .support import TASKS

_DEFAULT_CAPACITY = 4096
_DEFAULT_CHUNK = 32

_INKLING2_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_REQUIRED_SPECIAL_TOKENS = {
    "message_user": "<|message_user|>",
    "message_model": "<|message_model|>",
    "message_system": "<|message_system|>",
    "message_tool": "<|message_tool|>",
    "content_text": "<|content_text|>",
    "content_image": "<|content_image|>",
    "content_thinking": "<|content_thinking|>",
    "content_model_end_sampling": "<|content_model_end_sampling|>",
    "end_message": "<|end_message|>",
}


def _byte_unicode_tokens() -> list[str]:
    tokens: list[str] = []
    extra = 256
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (b >= 174):
            tokens.append(chr(b))
        else:
            tokens.append(chr(extra))
            extra += 1
    return tokens


def _validate_json_portable_values(doc: object) -> None:
    """Reject lone UTF-16 surrogates and non-finite JSON numbers so native parsing matches."""
    stack: list[object] = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            try:
                node.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "inkling2_loop tokenizer.json contains lone UTF-16 surrogate code point"
                ) from exc
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError("inkling2_loop tokenizer.json contains non-finite number")
        elif isinstance(node, int) and not isinstance(node, bool):
            if node < -(1 << 63) or node >= (1 << 64):
                raise ValueError("inkling2_loop tokenizer.json contains out-of-range integer")
        elif isinstance(node, dict):
            for k, v in node.items():
                stack.append(k)
                stack.append(v)
        elif isinstance(node, list):
            stack.extend(node)


def _bpe_encode_ids(
    chunks: tuple[str, ...],
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    ignore_merges: bool,
) -> list[int]:
    byte_map = _byte_unicode_tokens()
    out: list[int] = []
    for chunk in chunks:
        symbols = [byte_map[b] for b in chunk.encode("utf-8")]
        if ignore_merges:
            joined = "".join(symbols)
            if joined in vocab:
                out.append(vocab[joined])
                continue
        while len(symbols) >= 2:
            best_rank: int | None = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                rank = merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx < 0:
                break
            symbols[best_idx] = symbols[best_idx] + symbols[best_idx + 1]
            del symbols[best_idx + 1]
        out.extend(vocab[sym] for sym in symbols)
    return out


def _bpe_token_count(
    chunks: tuple[str, ...],
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    ignore_merges: bool,
) -> int:
    return len(_bpe_encode_ids(chunks, vocab, merge_ranks, ignore_merges))


_ASCII_INKLING2_SPLIT_RE = re.compile(
    r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[0-9]{1,3}"
    r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _chat_text_encode_ids(
    text: str,
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    ignore_merges: bool,
    non_special_added: tuple[tuple[str, int], ...],
) -> list[int]:
    """Encode ASCII chat text matching native Tokenizer::encode_chat_text."""
    if not text:
        return []
    if not non_special_added:
        return _bpe_encode_ids(
            tuple(_ASCII_INKLING2_SPLIT_RE.findall(text)), vocab, merge_ranks, ignore_merges
        )
    out: list[int] = []
    pos = 0
    scan = 0
    n = len(text)
    while scan < n:
        best_len = 0
        best_id = -1
        for literal, tid in non_special_added:
            if len(literal) > best_len and text.startswith(literal, scan):
                best_len = len(literal)
                best_id = tid
        if best_len == 0:
            scan += 1
            continue
        if scan > pos:
            out.extend(
                _bpe_encode_ids(
                    tuple(_ASCII_INKLING2_SPLIT_RE.findall(text[pos:scan])),
                    vocab,
                    merge_ranks,
                    ignore_merges,
                )
            )
        out.append(best_id)
        pos = scan + best_len
        scan = pos
    if pos < n:
        out.extend(
            _bpe_encode_ids(
                tuple(_ASCII_INKLING2_SPLIT_RE.findall(text[pos:])),
                vocab,
                merge_ranks,
                ignore_merges,
            )
        )
    return out


def _min_multimodal_prompt_tokens(
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    ignore_merges: bool,
    non_special_added: tuple[tuple[str, int], ...] = (),
    special_ids: set[int] | None = None,
) -> int:
    """Worst-case token count for a 1-tile formatted multimodal prompt across supported efforts."""
    effort_texts = (
        "Thinking effort level: 0",
        "Thinking effort level: 0.1",
        "Thinking effort level: 0.2",
        "Thinking effort level: 0.7",
        "Thinking effort level: 0.9",
        "Thinking effort level: 0.99",
    )
    max_effort = 0
    for text in effort_texts:
        emitted = _chat_text_encode_ids(text, vocab, merge_ranks, ignore_merges, non_special_added)
        if special_ids:
            bad = [tid for tid in emitted if tid in special_ids]
            if bad:
                raise ValueError(
                    f"inkling2_loop built-in effort text {text!r} produces reserved special "
                    f"token ID(s) {bad}"
                )
        max_effort = max(max_effort, len(emitted))
    # System effort message (3 control + effort text) + 1-tile user image message (4 tokens).
    return 3 + max_effort + 4


def _validate_tokenizer_doc(
    tokenizer_path: Path, cfg: Inkling2LoopConfig, *, raw_bytes: bytes | None = None
) -> tuple[dict[str, int], int]:
    """Validate tokenizer.json invariants expected by the C++ runtime and return (ids, min_mm_tokens)."""
    doc = (
        load_json_strict_bytes(raw_bytes, tokenizer_path)
        if raw_bytes is not None
        else load_json_strict(tokenizer_path)
    )
    _validate_json_portable_values(doc)
    if doc.get("version") != "1.0":
        raise ValueError(f"Unsupported inkling2_loop tokenizer version: {doc.get('version')!r}")
    for null_field in ("truncation", "padding", "normalizer"):
        if null_field not in doc or doc[null_field] is not None:
            raise ValueError(f"inkling2_loop tokenizer requires null '{null_field}'")

    model = doc.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or "dropout" not in model
        or model["dropout"] is not None
        or "unk_token" not in model
        or model["unk_token"] is not None
        or model.get("byte_fallback") is not False
        or model.get("fuse_unk") is not False
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("end_of_word_suffix") not in (None, "")
        or type(model.get("ignore_merges")) is not bool
    ):
        raise ValueError("Unsupported inkling2_loop BPE tokenizer model configuration")

    pre = doc.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise ValueError("Unsupported inkling2_loop pre_tokenizer layout")
    pretokenizers = pre.get("pretokenizers")
    if not isinstance(pretokenizers, list) or len(pretokenizers) != 2:
        raise ValueError("inkling2_loop pre_tokenizer must contain [Split, ByteLevel]")
    split_cfg, byte_cfg = pretokenizers
    if (
        not isinstance(split_cfg, dict)
        or split_cfg.get("type") != "Split"
        or split_cfg.get("behavior") != "Isolated"
        or split_cfg.get("invert") is not False
        or split_cfg.get("pattern") != {"Regex": _INKLING2_SPLIT_PATTERN}
    ):
        raise ValueError("Unsupported inkling2_loop Split pre_tokenizer pattern")
    if (
        not isinstance(byte_cfg, dict)
        or byte_cfg.get("type") != "ByteLevel"
        or byte_cfg.get("add_prefix_space") is not False
        or type(byte_cfg.get("trim_offsets")) is not bool
        or byte_cfg.get("use_regex") is not False
    ):
        raise ValueError("Unsupported inkling2_loop ByteLevel pre_tokenizer configuration")
    decoder = doc.get("decoder")
    if (
        not isinstance(decoder, dict)
        or decoder.get("type") != "ByteLevel"
        or type(decoder.get("add_prefix_space")) is not bool
        or type(decoder.get("trim_offsets")) is not bool
        or ("use_regex" in decoder and type(decoder["use_regex"]) is not bool)
    ):
        raise ValueError("Unsupported inkling2_loop ByteLevel decoder configuration")
    post = doc.get("post_processor")
    if post is not None:
        if (
            not isinstance(post, dict)
            or post.get("type") != "ByteLevel"
            or type(post.get("add_prefix_space")) is not bool
            or type(post.get("trim_offsets")) is not bool
            or ("use_regex" in post and type(post["use_regex"]) is not bool)
        ):
            raise ValueError("Unsupported inkling2_loop tokenizer post_processor configuration")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab or len(vocab) > cfg.text.unpadded_vocab_size:
        raise ValueError("inkling2_loop tokenizer.json has invalid base vocab size")
    seen_ids: set[int] = set()
    for token, tid in vocab.items():
        if (
            not isinstance(token, str)
            or not token
            or type(tid) is not int
            or not 0 <= tid < len(vocab)
        ):
            raise ValueError("Invalid or non-contiguous inkling2_loop base vocab entry")
        seen_ids.add(tid)
    if len(seen_ids) != len(vocab):
        raise ValueError("Duplicate IDs in inkling2_loop base vocab")
    for ch in _byte_unicode_tokens():
        if ch not in vocab:
            raise ValueError(f"inkling2_loop base vocab missing ByteLevel symbol {ch!r}")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("inkling2_loop tokenizer.json merges must be a list")
    merge_kind: type | None = None
    merge_ranks: dict[tuple[str, str], int] = {}
    rank = 0
    for entry in merges:
        if isinstance(entry, str):
            if merge_kind is None:
                merge_kind = str
            elif merge_kind is not str:
                raise ValueError("inkling2_loop BPE merges must not mix string and pair formats")
            if entry.startswith("#version"):
                continue
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Invalid inkling2_loop BPE merge string: {entry!r}")
            a, b = parts[0], parts[1]
        elif isinstance(entry, list):
            if merge_kind is None:
                merge_kind = list
            elif merge_kind is not list:
                raise ValueError("inkling2_loop BPE merges must not mix string and pair formats")
            if len(entry) != 2 or not all(isinstance(p, str) and p for p in entry):
                raise ValueError(f"Invalid inkling2_loop BPE merge pair: {entry!r}")
            a, b = entry[0], entry[1]
        else:
            raise ValueError(f"Invalid inkling2_loop BPE merge entry: {entry!r}")
        if a not in vocab or b not in vocab or (a + b) not in vocab:
            raise ValueError(f"inkling2_loop BPE merge references unknown token: {(a, b)!r}")
        pair = (a, b)
        if pair in merge_ranks:
            raise ValueError(f"Duplicate inkling2_loop BPE merge pair: {pair!r}")
        merge_ranks[pair] = rank
        rank += 1

    added = doc.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("inkling2_loop tokenizer.json added_tokens must be a list")
    content_to_id: dict[str, int] = dict(vocab)
    id_to_content: dict[int, str] = {tid: tok for tok, tid in vocab.items()}
    seen_added_ids: set[int] = set()
    seen_added_contents: set[str] = set()
    special_content_to_id: dict[str, int] = {}
    special_ids_set: set[int] = set()
    next_added_id = len(vocab)
    for item in added:
        if not isinstance(item, dict):
            raise ValueError("Invalid inkling2_loop added_token entry")
        tid = item.get("id")
        content = item.get("content")
        if (
            type(tid) is not int
            or not 0 <= tid < cfg.text.unpadded_vocab_size
            or not isinstance(content, str)
            or not content
            or type(item.get("special")) is not bool
        ):
            raise ValueError(f"Invalid inkling2_loop added_token entry: {item!r}")
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if flag not in item or type(item[flag]) is not bool or item[flag]:
                raise ValueError(
                    f"Unsupported inkling2_loop added_token flag {flag}={item.get(flag)!r}"
                )
        if tid in seen_added_ids or content in seen_added_contents:
            raise ValueError(
                f"Duplicate added_token entry for id={tid} content={content!r} in inkling2_loop tokenizer.json"
            )
        if tid in id_to_content and id_to_content[tid] != content:
            raise ValueError(f"Conflicting token id {tid} in inkling2_loop tokenizer.json")
        if content in content_to_id and content_to_id[content] != tid:
            raise ValueError(
                f"Conflicting token content {content!r} in inkling2_loop tokenizer.json"
            )
        if content not in vocab:
            if tid != next_added_id:
                raise ValueError(
                    f"Out-of-order inkling2_loop added_token {content!r} declares id {tid}, "
                    f"expected sequential Hugging Face id {next_added_id}"
                )
            next_added_id += 1
        seen_added_ids.add(tid)
        seen_added_contents.add(content)
        id_to_content[tid] = content
        content_to_id[content] = tid
        if item["special"]:
            special_content_to_id[content] = tid
            special_ids_set.add(tid)

    if len(id_to_content) != cfg.text.unpadded_vocab_size:
        raise ValueError(
            f"inkling2_loop tokenizer covers {len(id_to_content)} IDs, expected contiguous "
            f"[0, {cfg.text.unpadded_vocab_size})"
        )

    ids: dict[str, int] = {}
    for key, literal in _REQUIRED_SPECIAL_TOKENS.items():
        if literal not in special_content_to_id:
            raise ValueError(
                f"inkling2_loop tokenizer.json missing required special added token {literal!r}"
            )
        ids[key] = special_content_to_id[literal]
    if cfg.image_token_id not in special_ids_set or cfg.image_token_id in ids.values():
        raise ValueError(
            f"inkling2_loop tokenizer.json requires distinct special added token for "
            f"image_token_id={cfg.image_token_id}"
        )
    ids["image_token"] = cfg.image_token_id
    non_special_added = tuple(
        (item["content"], item["id"]) for item in added if not item["special"]
    )
    min_mm_input = _min_multimodal_prompt_tokens(
        vocab, merge_ranks, bool(model["ignore_merges"]), non_special_added, special_ids_set
    )
    return ids, min_mm_input


def validate_tokenizer_and_specials(
    tokenizer_path: Path, cfg: Inkling2LoopConfig, *, raw_bytes: bytes | None = None
) -> dict[str, int]:
    """Validate tokenizer.json invariants expected by the C++ runtime and resolve control IDs."""
    ids, _ = _validate_tokenizer_doc(tokenizer_path, cfg, raw_bytes=raw_bytes)
    return ids


_MAX_VISION_ATTN_ELEMENTS = 512 * 1024 * 1024
_MAX_VISION_PATCH_BYTES = 512 * 1024 * 1024


def compute_max_visual_tokens(vis, input_limit: int) -> int:
    """Derive the safe visual token cap from attention score and input buffer limits."""
    import math

    max_seq = int(math.isqrt(_MAX_VISION_ATTN_ELEMENTS // vis.num_attention_heads))
    by_attn = (max_seq - 1) // vis.merge_unit
    bytes_per_token = vis.merge_unit * vis.patch_features * 2
    by_buf = _MAX_VISION_PATCH_BYTES // bytes_per_token
    cap = min(input_limit, 1024, by_attn, by_buf)
    if cap < 1:
        raise ValueError(
            f"Vision configuration (heads={vis.num_attention_heads}, merge_unit={vis.merge_unit}, "
            f"patch_features={vis.patch_features}) exceeds attention/buffer safety limits"
        )
    return cap


def _read_checkpoint_notice_bytes(model_dir: Path, notice_name: str) -> bytes | None:
    """Read an optional checkpoint notice file only if it stays inside the checkpoint or HF cache."""
    resolved = resolve_contained_checkpoint_file(model_dir, notice_name)
    return None if resolved is None else resolved.read_bytes()


def build(request, writer) -> None:
    """Build a self-contained Inkling 2 Loop TensorRT bundle."""
    if request.family != "inkling2_loop":
        raise ValueError(f"inkling2_loop builder received unexpected family {request.family!r}")
    if request.task not in TASKS:
        raise ValueError(f"inkling2_loop supports tasks {TASKS}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"inkling2_loop supports backend='trt' only, got {request.backend!r}")
    if request.precision != "bf16":
        raise ValueError(f"inkling2_loop supports precision='bf16' only, got {request.precision!r}")
    if request.quantization not in (None, "none"):
        raise ValueError(f"inkling2_loop does not support quantization={request.quantization!r}")
    if request.max_batch_size != 1:
        raise ValueError(f"inkling2_loop requires max_batch_size=1, got {request.max_batch_size!r}")
    if request.tensor_parallel_size != 1:
        raise ValueError(
            f"inkling2_loop requires tensor_parallel_size=1, got {request.tensor_parallel_size!r}"
        )
    if request.context_parallel_size != 1:
        raise ValueError(
            f"inkling2_loop requires context_parallel_size=1, got {request.context_parallel_size!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("inkling2_loop does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("inkling2_loop does not support max_prefill_tokens")
    if request.fp32_layers:
        raise ValueError("inkling2_loop does not support fp32_layers overrides")
    if request.image_height is not None or request.image_width is not None:
        raise ValueError("inkling2_loop does not support fixed image_height/image_width overrides")
    if request.video_num_frames is not None:
        raise ValueError("inkling2_loop does not support video_num_frames overrides")
    if request.mtp_seq_len is not None:
        raise ValueError("inkling2_loop does not support mtp_seq_len")

    model_dir = Path(request.model_dir)
    cfg = Inkling2LoopConfig.from_dir(model_dir)
    resolved_tok = resolve_contained_checkpoint_file(model_dir, "tokenizer.json")
    if resolved_tok is None:
        raise ValueError(f"inkling2_loop requires tokenizer.json in {model_dir}")
    tokenizer_bytes = resolved_tok.read_bytes()
    special_ids, min_mm_input = _validate_tokenizer_doc(
        model_dir / "tokenizer.json", cfg, raw_bytes=tokenizer_bytes
    )

    max_capacity = min(262144, cfg.text.max_position_embeddings)
    capacity = (
        min(_DEFAULT_CAPACITY, max_capacity)
        if request.max_sequence_length is None
        else request.max_sequence_length
    )
    min_text_chat_input = min_mm_input - 1
    min_chat_prompt = min_mm_input if request.task == "images_text_to_text" else min_text_chat_input
    min_capacity = max(16, min_chat_prompt + 1)
    if type(capacity) is not int or capacity < min_capacity or capacity > max_capacity:
        raise ValueError(
            f"inkling2_loop max_sequence_length for task {request.task!r} must be an integer in "
            f"[{min_capacity}, {max_capacity}], got {capacity!r}"
        )
    input_limit = min(4096, capacity - 1)
    if input_limit < min_chat_prompt:
        raise ValueError(
            f"inkling2_loop max_input_length ({input_limit}) cannot fit a minimal formatted "
            f"{request.task!r} prompt ({min_chat_prompt} tokens)"
        )
    chunk = min(_DEFAULT_CHUNK, input_limit)
    verbose = bool(request.verbose)

    writer.set_header(family="inkling2_loop", task=request.task, backend=request.backend)
    writer.add_bytes("notices/inkling2_loop.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for notice_name in ("LICENSE", "NOTICE", "README.md"):
        notice_bytes = _read_checkpoint_notice_bytes(model_dir, notice_name)
        if notice_bytes is not None:
            writer.add_bytes(f"notices/checkpoint/{notice_name}", notice_bytes)

    meta: dict = {
        "format": 1,
        "precision": "bf16",
        "task": request.task,
        "max_input_length": input_limit,
        "capacity": capacity,
        "vocab_size": cfg.text.unpadded_vocab_size,
        "hidden_size": cfg.text.hidden_size,
        "eos_token_ids": list(cfg.text.eos_token_ids),
        "pad_token_id": cfg.text.pad_token_id,
        "special_tokens": special_ids,
    }

    from .decoder import write_language_decoder
    from .vision import build_vision_engine, load_vision_weights

    with SafetensorsCheckpoint(model_dir) as checkpoint:
        if request.task == "images_text_to_text":
            vis = cfg.vision
            ip = cfg.image_processor
            # Derive the visual token cap from heads * (tokens * merge_unit + 1)^2 and input buffer bounds.
            max_visual = compute_max_visual_tokens(vis, input_limit)
            meta["visual"] = {
                "max_tokens": max_visual,
                "num_heads": vis.num_attention_heads,
                "patch_size": vis.patch_size,
                "spatial_merge_size": vis.spatial_merge_size,
                "tile_height": ip.tile_height,
                "tile_width": ip.tile_width,
                "pad_value": ip.pad_value,
                "rescale_factor": ip.rescale_factor,
                "image_mean": list(ip.image_mean),
                "image_std": list(ip.image_std),
                "posemb_grid_size": vis.posemb_grid_size,
                "head_dim": vis.head_dim,
                "rope_theta": vis.rope_theta,
                "text_hidden_size": vis.text_hidden_size,
            }
            plan = build_vision_engine(
                vis,
                load_vision_weights(checkpoint, vis),
                max_visual * vis.merge_unit,
                verbose=verbose,
            )
            with writer.open_section("visual.plan") as sink:
                sink.write(plan)
            del plan

        meta["decoder"] = write_language_decoder(
            checkpoint, writer, cfg.text, chunk=chunk, capacity=capacity, verbose=verbose
        )

        # In multimodal builds, every checkpoint tensor must be consumed; in text-only builds, only vision tensors remain unused.
        unused = checkpoint.unused()
        if request.task == "text_continuation":
            unused = [k for k in unused if not k.startswith("model.visual.")]
        if unused:
            raise ValueError(f"Unmapped checkpoint tensors ({len(unused)}): {unused[:5]}")

    with writer.open_section("tokenizer.json") as out:
        out.write(tokenizer_bytes)
    writer.add_json("runtime.json", meta)
