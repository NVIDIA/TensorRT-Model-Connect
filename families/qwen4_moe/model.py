# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE bundle builder entry point."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeConfig, _load_json_strict, load_config
from .support import TASKS

_DEFAULT_CAPACITY = 4096
_DEFAULT_CHUNK = 16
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


def _notice_bytes(folder: Path, name: str) -> bytes | None:
    # HF snapshots use relative links to immutable objects in this repo's blobs
    # directory. Never package the contents of an arbitrary external link.
    folder = folder.resolve(strict=True)
    path = folder / name
    if path.is_symlink():
        path = path.resolve(strict=True)
        if not path.is_relative_to(folder):
            cache_blobs = folder.parent.parent / "blobs"
            if not (
                folder.parent.name == "snapshots"
                and folder.parent.parent.name.startswith("models--")
                and re.fullmatch(r"[a-f0-9]{40}", folder.name)
                and path.parent == cache_blobs
                and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", path.name)
            ):
                raise ValueError(f"Checkpoint notice points outside its model directory: {name}")
    elif not path.exists():
        return None
    expected = path.lstat()
    if not stat.S_ISREG(expected.st_mode):
        raise ValueError(f"Checkpoint notice must be a regular file: {name}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as source:
        if not os.path.samestat(expected, os.fstat(source.fileno())):
            raise ValueError(f"Checkpoint notice must be a regular file: {name}")
        return source.read()


def _write_notices(writer, model_dir: Path, draft_dir: Path | None) -> None:
    writer.add_bytes("notices/qwen4_moe.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for folder, role in ((model_dir, "checkpoint"), (draft_dir, "draft")):
        if folder is None:
            continue
        for name in ("LICENSE", "NOTICE", "README.md"):
            contents = _notice_bytes(folder, name)
            if contents is not None:
                writer.add_bytes(f"notices/{role}/{name}", contents)


def build(request, writer) -> None:
    """Build a self-contained Qwen4-MoE TensorRT bundle."""
    if request.family != "qwen4_moe":
        raise ValueError(f"qwen4_moe builder received unexpected family {request.family!r}")
    if request.task not in TASKS:
        raise ValueError(f"qwen4_moe supports tasks {TASKS}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"qwen4_moe supports backend='trt' only, got {request.backend!r}")
    if request.precision not in ("bf16", "fp16"):
        raise ValueError(f"qwen4_moe supports BF16 and FP16, got {request.precision!r}")
    if request.quantization not in (None, "none", "nvfp4"):
        raise ValueError(f"qwen4_moe does not support quantization={request.quantization!r}")
    if getattr(request, "max_batch_size", 1) != 1:
        raise ValueError(f"qwen4_moe requires max_batch_size=1, got {request.max_batch_size!r}")
    if getattr(request, "tensor_parallel_size", 1) != 1:
        raise ValueError(
            f"qwen4_moe requires tensor_parallel_size=1, got {request.tensor_parallel_size!r}"
        )
    if getattr(request, "context_parallel_size", 1) != 1:
        raise ValueError(
            f"qwen4_moe requires context_parallel_size=1, got {request.context_parallel_size!r}"
        )
    if getattr(request, "dynamic_kv_cache", None):
        raise NotImplementedError("qwen4_moe does not support dynamic_kv_cache")
    if getattr(request, "fp32_layers", None):
        raise ValueError("qwen4_moe does not support fp32_layers overrides")
    if getattr(request, "image_height", None) is not None or getattr(request, "image_width", None) is not None:
        raise ValueError("qwen4_moe does not support fixed image_height/image_width overrides")
    if getattr(request, "video_num_frames", None) is not None:
        raise ValueError("qwen4_moe does not support fixed video_num_frames overrides")
    length = request.mtp_seq_len
    if length is not None and (request.precision != "fp16" or type(length) is not int or not 2 <= length <= _DEFAULT_CHUNK):
        raise ValueError("Qwen4-MoE MTP needs FP16 and a verification length between 2 and 16")

    model_dir = Path(request.model_dir)
    cfg = load_config(model_dir)
    if cfg.mixed_nvfp4 != (request.quantization == "nvfp4") or (cfg.mixed_nvfp4 and request.precision != "fp16"):
        raise ValueError("Qwen4-MoE mixed checkpoints require FP16 compute and nvfp4 quantization")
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
    chunk = min(_DEFAULT_CHUNK, input_limit)
    if length is not None and length > chunk:
        raise ValueError("Qwen4-MoE MTP verification exceeds the chunk profile")
    from .draft_config import verification_policy

    verify_policy = verification_policy(request, cfg, input_limit)
    draft_dir = getattr(request, "draft_dir", None)
    draft = None
    if draft_dir is not None:
        from .draft_config import DFlash2Config

        if length is not None or request.precision != "fp16" or chunk < 8:
            raise ValueError("Qwen4-MoE DFlash2 requires FP16 and an eight-row verification profile")
        draft = DFlash2Config.from_dict(
            _load_json_strict(Path(draft_dir) / "config.json"),
            {
                "hidden_size": cfg.text.hidden_size,
                "vocab_size": cfg.text.vocab_size,
                "num_hidden_layers": cfg.text.num_hidden_layers,
            },
        )
    verbose = bool(request.verbose)

    writer.set_header(family="qwen4_moe", task=request.task, backend=request.backend)
    _write_notices(writer, model_dir, draft_dir)

    if request.precision == "fp16":
        from .edge_llm.dispatch import try_build

        if try_build(request, writer, cfg, input_limit, capacity, verify_policy=verify_policy):
            return

    meta: dict = {
        "format": 1,
        "precision": request.precision,
        "task": request.task,
        "max_input_length": input_limit,
        "capacity": capacity,
        "vocab_size": cfg.text.vocab_size,
        "hidden_size": cfg.text.hidden_size,
        "eos_token_ids": list(cfg.eos_token_ids),
        "special_tokens": special_ids,
    }

    import tensorrt as trt

    from .decoder import write_language_decoder
    from .vision import build_vision_engine, load_vision_weights

    with SafetensorsCheckpoint(model_dir, precision=request.precision) as checkpoint:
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
                dtype=trt.float16 if request.precision == "fp16" else trt.bfloat16,
            )
            with writer.open_section("visual.plan") as sink:
                sink.write(plan)
            del plan

        if length is not None:
            from .native_mtp import write_predictor

            metadata = _load_json_strict(model_dir / "config.json")["text_config"]
            write_predictor(checkpoint, writer, cfg.text, metadata, chunk, capacity, verbose=verbose)
        if draft is not None:
            from .native_dflash2 import load_draft_weights, write_draft_stages

            weights = load_draft_weights(Path(draft_dir), draft)
            write_draft_stages(writer, draft, weights, chunk, capacity)
            del weights
        write_language_decoder(
            checkpoint, writer, cfg.text, chunk=chunk, capacity=capacity, verbose=verbose,
            mixed_nvfp4=cfg.mixed_nvfp4, mtp_seq_len=length, draft=draft, verify_policy=verify_policy,
        )

    with writer.open_section("tokenizer.json") as out, tokenizer_path.open("rb") as src:
        shutil.copyfileobj(src, out, length=1 << 20)
    writer.add_json("runtime.json", meta)
