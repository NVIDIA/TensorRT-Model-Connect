# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE bundle builder entry point."""

from __future__ import annotations

from pathlib import Path
import shutil

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeConfig, _load_json_strict, load_config
from .native_kernels import ensure_gdn_kernels
from .support import TASKS

_DEFAULT_CAPACITY = 4096
_DEFAULT_CHUNK = 16
_DEFAULT_DYNAMIC_CHUNK = 128
_QWEN4_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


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


def _resolve_tokenizer_json(model_dir: Path) -> Path:
    compat = model_dir / "tokenizer-compat" / "tokenizer.json"
    if compat.is_file():
        return compat
    direct = model_dir / "tokenizer.json"
    if direct.is_file():
        return direct
    raise ValueError(
        f"qwen4_moe requires tokenizer-compat/tokenizer.json or tokenizer.json in {model_dir}"
    )


def _validate_tokenizer_and_specials(tokenizer_path: Path, cfg: Qwen4MoeConfig) -> dict[str, int]:
    """Mirror every C++ runtime tokenizer.json invariant and resolve Qwen4 control token IDs."""
    doc = _load_json_strict(tokenizer_path)
    if doc.get("version") != "1.0":
        raise ValueError(f"Unsupported qwen4_moe tokenizer version: {doc.get('version')!r}")
    for null_field in ("truncation", "padding", "normalizer"):
        if null_field not in doc or doc[null_field] is not None:
            raise ValueError(f"qwen4_moe tokenizer requires null '{null_field}'")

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
        or model.get("continuing_subword_prefix") != ""
        or model.get("end_of_word_suffix") != ""
        or type(model.get("ignore_merges")) is not bool
    ):
        raise ValueError("Unsupported qwen4_moe BPE tokenizer model configuration")

    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    split = {
        "type": "Split",
        "behavior": "Isolated",
        "invert": False,
        "pattern": {"Regex": _QWEN4_SPLIT_PATTERN},
    }
    pre = doc.get("pre_tokenizer")
    if (
        not isinstance(pre, dict)
        or pre.get("type") != "Sequence"
        or pre.get("pretokenizers") != [split, byte_level]
        or doc.get("decoder") != byte_level
        or doc.get("post_processor") != byte_level
    ):
        raise ValueError("Unsupported qwen4_moe pre-tokenizer/decoder layout")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab or len(vocab) > cfg.text.vocab_size:
        raise ValueError("qwen4_moe tokenizer.json has invalid vocab size")
    seen_ids: set[int] = set()
    for token, tid in vocab.items():
        if not isinstance(token, str) or not token or type(tid) is not int or not 0 <= tid < len(vocab):
            raise ValueError("Invalid or non-contiguous qwen4_moe base vocab entry")
        if tid in seen_ids:
            raise ValueError(f"Duplicate qwen4_moe base vocab id: {tid}")
        seen_ids.add(tid)
    for byte_tok in _byte_unicode_tokens():
        if byte_tok not in vocab:
            raise ValueError("qwen4_moe tokenizer must contain all 256 byte tokens")

    merges = model.get("merges")
    if not isinstance(merges, list) or len(merges) > len(vocab) + 1:
        raise ValueError("Invalid qwen4_moe BPE merges list")
    merge_kind = 0
    seen_merges: set[tuple[str, str]] = set()
    for entry in merges:
        if isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            if merge_kind == 2:
                raise ValueError("Mixed string and array BPE merges are invalid")
            merge_kind = 1
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Malformed qwen4_moe BPE merge: {entry!r}")
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and all(isinstance(x, str) and x for x in entry):
            if merge_kind == 1:
                raise ValueError("Mixed string and array BPE merges are invalid")
            merge_kind = 2
            left, right = entry
        else:
            raise ValueError("Invalid qwen4_moe BPE merge entry")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"qwen4_moe BPE merge outside vocab: {(left, right)!r}")
        if (left, right) in seen_merges:
            raise ValueError(f"Duplicate qwen4_moe BPE merge: {(left, right)!r}")
        seen_merges.add((left, right))

    added = doc.get("added_tokens")
    if not isinstance(added, list) or len(added) > cfg.text.vocab_size - len(vocab):
        raise ValueError("qwen4_moe tokenizer.json has invalid added_tokens")
    by_content: dict[str, int] = {}
    expected_id = len(vocab)
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("Malformed added_tokens entry in tokenizer.json")
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if entry.get(flag) is not False:
                raise ValueError(f"qwen4_moe added token requires {flag}=False")
        if type(entry.get("special")) is not bool:
            raise ValueError("qwen4_moe added token requires boolean special")
        content = entry.get("content")
        token_id = entry.get("id")
        if (
            not isinstance(content, str)
            or not content
            or type(token_id) is not int
            or token_id != expected_id
            or content in vocab
            or content in by_content
        ):
            raise ValueError(f"Invalid or non-contiguous added token: {entry!r}")
        expected_id += 1
        by_content[content] = token_id

    required_tokens = {
        "endoftext": "<|endoftext|>",
        "im_start": "<|im_start|>",
        "im_end": "<|im_end|>",
        "vision_start": "<|vision_start|>",
        "vision_end": "<|vision_end|>",
        "image_pad": "<|image_pad|>",
        "video_pad": "<|video_pad|>",
        "think_start": "<think>",
        "think_end": "</think>",
    }
    ids: dict[str, int] = {}
    for key, literal in required_tokens.items():
        if literal not in by_content:
            raise ValueError(f"qwen4_moe tokenizer.json is missing control token {literal!r}")
        ids[key] = by_content[literal]

    expected_matches = {
        "image_pad": cfg.image_token_id,
        "video_pad": cfg.video_token_id,
        "vision_start": cfg.vision_start_token_id,
        "vision_end": cfg.vision_end_token_id,
    }
    for key, expected_id in expected_matches.items():
        if ids[key] != expected_id:
            raise ValueError(
                f"qwen4_moe tokenizer {key} id ({ids[key]}) disagrees with config ({expected_id})"
            )
    return ids


def build(request, writer) -> None:
    """Build a self-contained Qwen4-MoE TensorRT bundle."""
    if request.family != "qwen4_moe":
        raise ValueError(f"qwen4_moe builder received unexpected family {request.family!r}")
    if request.task not in TASKS:
        raise ValueError(f"qwen4_moe supports tasks {TASKS}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"qwen4_moe supports backend='trt' only, got {request.backend!r}")
    if request.precision != "bf16":
        raise ValueError(f"qwen4_moe supports precision='bf16' only, got {request.precision!r}")
    if request.quantization not in (None, "none"):
        raise ValueError(f"qwen4_moe does not support quantization={request.quantization!r}")
    if request.max_batch_size != 1:
        raise ValueError(f"qwen4_moe requires max_batch_size=1, got {request.max_batch_size!r}")
    if request.tensor_parallel_size != 1:
        raise ValueError(
            f"qwen4_moe requires tensor_parallel_size=1, got {request.tensor_parallel_size!r}"
        )
    if request.context_parallel_size != 1:
        raise ValueError(
            f"qwen4_moe requires context_parallel_size=1, got {request.context_parallel_size!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("qwen4_moe does not support dynamic_kv_cache")
    if request.fp32_layers:
        raise ValueError("qwen4_moe does not support fp32_layers overrides")
    if request.image_height is not None or request.image_width is not None:
        raise ValueError("qwen4_moe does not support fixed image_height/image_width overrides")
    if request.video_num_frames is not None:
        raise ValueError("qwen4_moe does not support fixed video_num_frames overrides")
    if request.mtp_seq_len is not None:
        raise ValueError("qwen4_moe does not support mtp_seq_len")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("qwen4_moe does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    cfg = load_config(model_dir)
    tokenizer_path = _resolve_tokenizer_json(model_dir)
    special_ids = _validate_tokenizer_and_specials(tokenizer_path, cfg)

    capacity = (
        _DEFAULT_CAPACITY if request.max_sequence_length is None else request.max_sequence_length
    )
    compress = cfg.text.indexer_compress_ratio
    if (
        type(capacity) is not int
        or capacity < compress
        or capacity > cfg.text.max_position_embeddings
        or capacity > 262144
        or capacity % compress != 0
    ):
        raise ValueError(
            f"qwen4_moe max_sequence_length must be an integer in [{compress}, "
            f"{min(262144, cfg.text.max_position_embeddings)}] divisible by {compress}, "
            f"got {capacity!r}"
        )
    input_limit = min(4096, capacity - 1)
    if input_limit < 1:
        raise ValueError("qwen4_moe max_sequence_length must leave room for generation")
    has_linear_attention = any(lt == "linear_attention" for lt in cfg.text.layer_types)
    if has_linear_attention:
        ensure_gdn_kernels()
    use_byok_gdn = has_linear_attention
    default_chunk = _DEFAULT_DYNAMIC_CHUNK if use_byok_gdn else _DEFAULT_CHUNK
    chunk = min(default_chunk, input_limit)
    verbose = bool(request.verbose)

    writer.set_header(family="qwen4_moe", task=request.task, backend=request.backend)
    writer.add_bytes("notices/qwen4_moe.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for notice_name in ("LICENSE", "NOTICE", "README.md"):
        candidate = model_dir / notice_name
        if candidate.is_file():
            writer.add_bytes(f"notices/checkpoint/{notice_name}", candidate.read_bytes())

    meta: dict = {
        "format": 1,
        "precision": "bf16",
        "task": request.task,
        "max_input_length": input_limit,
        "capacity": capacity,
        "vocab_size": cfg.text.vocab_size,
        "hidden_size": cfg.text.hidden_size,
        "eos_token_ids": list(cfg.eos_token_ids),
        "special_tokens": special_ids,
    }

    from .decoder import write_language_decoder
    from .vision import build_vision_engine, load_vision_weights

    with SafetensorsCheckpoint(model_dir) as checkpoint:
        if request.task in ("images_text_to_text", "video_text_to_text"):
            vis = cfg.vision
            vp = cfg.visual_processor
            # Match the visual profile maximum to the language prompt budget so any image that fits
            # the context window (such as 1024x1536 -> 1536 tokens at 4096 context) is accepted.
            max_visual = input_limit
            meta["visual"] = {
                "max_tokens": max_visual,
                "image_min_pixels": vp.image_min_pixels,
                "image_max_pixels": vp.image_max_pixels,
                "video_min_pixels": vp.video_min_pixels,
                "video_max_pixels": vp.video_max_pixels,
                "image_mean": list(vp.image_mean),
                "image_std": list(vp.image_std),
                "hidden": vis.out_hidden_size,
                "patch": vis.patch_size,
                "temporal": vis.temporal_patch_size,
                "merge": vis.spatial_merge_size,
                "positions": vis.num_position_embeddings,
                "head_dim": vis.head_dim,
                "theta": vis.rope_theta,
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

        write_language_decoder(
            checkpoint,
            writer,
            cfg.text,
            chunk=chunk,
            capacity=capacity,
            use_byok_gdn=use_byok_gdn,
            verbose=verbose,
        )

    with writer.open_section("tokenizer.json") as out, tokenizer_path.open("rb") as src:
        shutil.copyfileobj(src, out, length=1 << 20)
    writer.add_json("runtime.json", meta)
