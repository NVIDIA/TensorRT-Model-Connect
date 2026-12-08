# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and load RoFormer masked language model config, tokenizer files, and weights."""

from __future__ import annotations

import io
import json
import math
import pickletools
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np


@dataclass(frozen=True)
class RoFormerConfigSpec:
    vocab_size: int
    embedding_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int
    type_vocab_size: int
    layer_norm_eps: float
    pad_token_id: int
    rotary_value: bool
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class TokenizerAssets:
    vocab_bytes: bytes
    splits_bytes: bytes
    pad_token_id: int
    unk_token_id: int
    cls_token_id: int
    sep_token_id: int
    mask_token_id: int


_MAX_MERGES = 65536
_MAX_CONFIG_BYTES = 1024 * 1024
_MAX_VOCAB_BYTES = 16 * 1024 * 1024
_MAX_SPLITS_BYTES = 8 * 1024 * 1024
_SPECIAL_TOKENS = (
    ("pad_token_id", "[PAD]"),
    ("unk_token_id", "[UNK]"),
    ("cls_token_id", "[CLS]"),
    ("sep_token_id", "[SEP]"),
    ("mask_token_id", "[MASK]"),
)


def _reject_duplicate_keys(entries: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"duplicate RoFormer configuration key: {key}")
        result[key] = value
    return result


def _has_disallowed_token_char(text: str) -> bool:
    return any(
        ch.isspace() or ord(ch) <= 0x20 or ord(ch) == 0x7F or (0x80 <= ord(ch) <= 0x9F)
        for ch in text
    )


def _read_utf8_no_nul(path: Path, label: str, max_bytes: int) -> str:
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"RoFormer {label} exceeds maximum size of {max_bytes} bytes")
    if b"\x00" in raw:
        raise ValueError(f"RoFormer {label} contains a raw NUL byte")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"RoFormer {label} is not valid UTF-8") from error


def _require_int(raw: dict[str, object], name: str, default: object, minimum: int, maximum: int) -> int:
    value = raw[name] if name in raw else default
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"RoFormer {name} must be an integer in [{minimum}, {maximum}]")
    return value


def _require_bool(raw: dict[str, object], name: str, default: bool) -> bool:
    value = raw[name] if name in raw else default
    if type(value) is not bool:
        raise ValueError(f"RoFormer {name} must be a boolean")
    return value


def load_config(model_dir: str | Path) -> RoFormerConfigSpec:
    directory = Path(model_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"RoFormer config.json not found in {directory}")
    text = _read_utf8_no_nul(config_path, "config.json", _MAX_CONFIG_BYTES)
    try:
        raw = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"RoFormer config.json is invalid JSON: {error}") from error
    if not isinstance(raw, dict) or raw.get("model_type") != "roformer":
        raise ValueError("expected RoFormer config.json with model_type='roformer'")
    if raw.get("architectures") != ["RoFormerForMaskedLM"]:
        raise ValueError("RoFormer requires architectures=['RoFormerForMaskedLM']")

    if _require_bool(raw, "is_decoder", False):
        raise ValueError("RoFormer masked LM requires is_decoder=False")
    if _require_bool(raw, "add_cross_attention", False):
        raise ValueError("RoFormer masked LM requires add_cross_attention=False")
    hidden_act = raw["hidden_act"] if "hidden_act" in raw else "gelu"
    if type(hidden_act) is not str or hidden_act != "gelu":
        raise ValueError(f"unsupported RoFormer hidden_act: {hidden_act!r}")
    chunk_ff = _require_int(raw, "chunk_size_feed_forward", 0, 0, 65536)
    if chunk_ff != 0:
        raise ValueError("RoFormer chunk_size_feed_forward must be 0")

    vocab_size = _require_int(raw, "vocab_size", 50000, 5, 262144)
    hidden_size = _require_int(raw, "hidden_size", 768, 2, 16384)
    raw_emb = raw.get("embedding_size") if "embedding_size" in raw else None
    if raw_emb is None:
        embedding_size = hidden_size
    elif type(raw_emb) is int and 2 <= raw_emb <= 16384:
        embedding_size = raw_emb
    else:
        raise ValueError("RoFormer embedding_size must be null or an integer in [2, 16384]")

    num_hidden_layers = _require_int(raw, "num_hidden_layers", 12, 1, 128)
    num_attention_heads = _require_int(raw, "num_attention_heads", 12, 1, hidden_size)
    if hidden_size % num_attention_heads != 0:
        raise ValueError("RoFormer hidden_size must be divisible by num_attention_heads")
    head_dim = hidden_size // num_attention_heads
    if head_dim % 2 != 0:
        raise ValueError("RoFormer attention head width must be even for rotary embeddings")

    intermediate_size = _require_int(raw, "intermediate_size", 3072, 1, 65536)
    max_position_embeddings = _require_int(raw, "max_position_embeddings", 1536, 2, 16384)
    type_vocab_size = _require_int(raw, "type_vocab_size", 2, 1, 256)

    raw_eps = raw["layer_norm_eps"] if "layer_norm_eps" in raw else 1e-12
    smallest_normal = float(np.finfo(np.float32).tiny)
    if type(raw_eps) is int:
        if raw_eps != 1:
            raise ValueError("RoFormer layer_norm_eps must be finite normal FP32 in (0, 1]")
        eps_val = 1.0
    elif type(raw_eps) is float:
        if (
            not math.isfinite(raw_eps)
            or not smallest_normal <= raw_eps <= 1.0
            or float(np.float32(raw_eps)) <= 0.0
        ):
            raise ValueError("RoFormer layer_norm_eps must be finite normal FP32 in (0, 1]")
        eps_val = float(np.float32(raw_eps))
    else:
        raise ValueError("RoFormer layer_norm_eps must be finite normal FP32 in (0, 1]")

    pad_token_id = _require_int(raw, "pad_token_id", 0, 0, vocab_size - 1)
    rotary_value = _require_bool(raw, "rotary_value", False)
    tie_word_embeddings = _require_bool(raw, "tie_word_embeddings", True)

    return RoFormerConfigSpec(
        vocab_size=vocab_size,
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        layer_norm_eps=eps_val,
        pad_token_id=pad_token_id,
        rotary_value=rotary_value,
        tie_word_embeddings=tie_word_embeddings,
    )


def _resolve_tokenizer_pair(directory: Path) -> tuple[Path, Path]:
    nested_vocab = directory / "tokenizer" / "new_vocab.txt"
    nested_splits = directory / "tokenizer" / "new_splits.txt"
    flat_vocab = directory / "new_vocab.txt"
    flat_splits = directory / "new_splits.txt"

    nested_any = nested_vocab.exists() or nested_splits.exists()
    if nested_any:
        if not (nested_vocab.is_file() and nested_splits.is_file()):
            raise FileNotFoundError(
                f"incomplete RoFormer tokenizer directory in {directory / 'tokenizer'}: "
                "both new_vocab.txt and new_splits.txt are required"
            )
        return nested_vocab, nested_splits

    if flat_vocab.exists() or flat_splits.exists():
        if not (flat_vocab.is_file() and flat_splits.is_file()):
            raise FileNotFoundError(
                f"incomplete RoFormer tokenizer files in {directory}: "
                "both new_vocab.txt and new_splits.txt are required"
            )
        return flat_vocab, flat_splits

    raise FileNotFoundError(
        f"RoFormer SMILES SPE tokenizer files (tokenizer/new_vocab.txt and "
        f"tokenizer/new_splits.txt) were not found in {directory}"
    )


def load_tokenizer_assets(model_dir: str | Path, config: RoFormerConfigSpec) -> TokenizerAssets:
    directory = Path(model_dir)
    vocab_path, splits_path = _resolve_tokenizer_pair(directory)

    vocab_text = _read_utf8_no_nul(vocab_path, "new_vocab.txt", _MAX_VOCAB_BYTES)
    if "\r" in vocab_text:
        raise ValueError("RoFormer new_vocab.txt must use LF line endings without CR")
    if not vocab_text:
        raise ValueError("RoFormer new_vocab.txt is empty")
    vocab_end = len(vocab_text) - 1 if vocab_text.endswith("\n") else len(vocab_text)
    vocab_lines: list[str] = []
    token_to_id: dict[str, int] = {}
    pos = 0
    while True:
        nl = vocab_text.find("\n", pos, vocab_end)
        token = vocab_text[pos:vocab_end] if nl < 0 else vocab_text[pos:nl]
        index = len(vocab_lines)
        if index >= config.vocab_size:
            raise ValueError(
                f"RoFormer new_vocab.txt exceeds expected vocab_size={config.vocab_size}"
            )
        if not token or _has_disallowed_token_char(token):
            raise ValueError(f"RoFormer new_vocab.txt entry {index} is empty or contains whitespace")
        if token in token_to_id:
            raise ValueError(f"duplicate RoFormer vocabulary token: {token!r}")
        token_to_id[token] = index
        vocab_lines.append(token)
        if nl < 0:
            break
        pos = nl + 1
    if len(vocab_lines) != config.vocab_size:
        raise ValueError(
            f"RoFormer new_vocab.txt has {len(vocab_lines)} entries, expected {config.vocab_size}"
        )

    special_ids: dict[str, int] = {}
    for field_name, literal in _SPECIAL_TOKENS:
        if literal not in token_to_id:
            raise ValueError(f"RoFormer new_vocab.txt is missing required special token {literal!r}")
        special_ids[field_name] = token_to_id[literal]
    if special_ids["pad_token_id"] != config.pad_token_id:
        raise ValueError(
            f"RoFormer config pad_token_id={config.pad_token_id} disagrees with "
            f"[PAD]={special_ids['pad_token_id']} in new_vocab.txt"
        )

    splits_text = _read_utf8_no_nul(splits_path, "new_splits.txt", _MAX_SPLITS_BYTES)
    if not splits_text:
        raise ValueError(f"RoFormer new_splits.txt must contain 1..{_MAX_MERGES} merge rules")
    splits_end = len(splits_text) - 1 if splits_text.endswith("\n") else len(splits_text)
    canonical_splits: list[str] = []
    spos = 0
    line_no = 0
    while True:
        nl = splits_text.find("\n", spos, splits_end)
        raw_line = splits_text[spos:splits_end] if nl < 0 else splits_text[spos:nl]
        line_no += 1
        if line_no > _MAX_MERGES:
            raise ValueError(f"RoFormer new_splits.txt must contain 1..{_MAX_MERGES} merge rules")
        stripped = raw_line.strip("\r ")
        parts = stripped.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1] or any(
            _has_disallowed_token_char(part) for part in parts
        ):
            raise ValueError(f"invalid RoFormer SPE merge rule on line {line_no}: {raw_line!r}")
        canonical_splits.append(f"{parts[0]} {parts[1]}")
        if nl < 0:
            break
        spos = nl + 1

    vocab_bytes = ("\n".join(vocab_lines) + "\n").encode("utf-8")
    splits_bytes = ("\n".join(canonical_splits) + "\n").encode("utf-8")
    if len(vocab_bytes) > _MAX_VOCAB_BYTES or len(splits_bytes) > _MAX_SPLITS_BYTES:
        raise ValueError("RoFormer canonicalized tokenizer section exceeds runtime byte bounds")

    return TokenizerAssets(
        vocab_bytes=vocab_bytes,
        splits_bytes=splits_bytes,
        pad_token_id=special_ids["pad_token_id"],
        unk_token_id=special_ids["unk_token_id"],
        cls_token_id=special_ids["cls_token_id"],
        sep_token_id=special_ids["sep_token_id"],
        mask_token_id=special_ids["mask_token_id"],
    )


def expected_weight_shapes(config: RoFormerConfigSpec) -> dict[str, tuple[int, ...]]:
    emb = config.embedding_size
    hid = config.hidden_size
    inter = config.intermediate_size
    shapes: dict[str, tuple[int, ...]] = {
        "roformer.embeddings.word_embeddings.weight": (config.vocab_size, emb),
        "roformer.embeddings.token_type_embeddings.weight": (config.type_vocab_size, emb),
        "roformer.embeddings.LayerNorm.weight": (emb,),
        "roformer.embeddings.LayerNorm.bias": (emb,),
        "roformer.encoder.embed_positions.weight": (config.max_position_embeddings, config.head_dim),
        "cls.predictions.transform.dense.weight": (emb, hid),
        "cls.predictions.transform.dense.bias": (emb,),
        "cls.predictions.transform.LayerNorm.weight": (emb,),
        "cls.predictions.transform.LayerNorm.bias": (emb,),
    }
    if emb != hid:
        shapes["roformer.embeddings_project.weight"] = (hid, emb)
        shapes["roformer.embeddings_project.bias"] = (hid,)
    for index in range(config.num_hidden_layers):
        layer = f"roformer.encoder.layer.{index}"
        for proj in ("query", "key", "value"):
            shapes[f"{layer}.attention.self.{proj}.weight"] = (hid, hid)
            shapes[f"{layer}.attention.self.{proj}.bias"] = (hid,)
        shapes[f"{layer}.attention.output.dense.weight"] = (hid, hid)
        shapes[f"{layer}.attention.output.dense.bias"] = (hid,)
        shapes[f"{layer}.attention.output.LayerNorm.weight"] = (hid,)
        shapes[f"{layer}.attention.output.LayerNorm.bias"] = (hid,)
        shapes[f"{layer}.intermediate.dense.weight"] = (inter, hid)
        shapes[f"{layer}.intermediate.dense.bias"] = (inter,)
        shapes[f"{layer}.output.dense.weight"] = (hid, inter)
        shapes[f"{layer}.output.dense.bias"] = (hid,)
        shapes[f"{layer}.output.LayerNorm.weight"] = (hid,)
        shapes[f"{layer}.output.LayerNorm.bias"] = (hid,)
    return shapes


_MAX_META_ENTRY_BYTES = 4 * 1024 * 1024
_MAX_ZIP_CENTRAL_DIR_BYTES = 4 * 1024 * 1024
_MAX_ZIP_ENTRIES = 4096
_MAX_TOTAL_STORAGE_BYTES = 2 * 1024 * 1024 * 1024
_DTYPE_SPECS: dict[str, tuple[np.dtype, int]] = {
    "FloatStorage": (np.dtype("<f4"), 4),
    "HalfStorage": (np.dtype("<f2"), 2),
    "BFloat16Storage": (np.dtype(ml_dtypes.bfloat16), 2),
}


@dataclass(frozen=True)
class _ParsedTensorSpec:
    dtype: str
    key: str
    storage_numel: int
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _parse_data_pkl_opcodes(pkl_bytes: bytes) -> dict[str, object]:
    """Lexically scan PyTorch's data.pkl via pickletools.genops without executing pickle."""
    memo: dict[object, object] = {}
    stack: list[object] = []
    marks: list[int] = []
    max_stack = 8192
    max_ops = 131072
    total_entries = 0
    for op_idx, (op, arg, _) in enumerate(pickletools.genops(pkl_bytes)):
        if op_idx > max_ops or len(stack) > max_stack or len(memo) > max_stack or total_entries > max_ops:
            raise ValueError("RoFormer data.pkl exceeds parser resource bounds")
        name = op.name
        if name in ("PROTO", "FRAME"):
            continue
        if name == "STOP":
            if marks or len(stack) != 1 or not isinstance(stack[0], dict):
                raise ValueError("RoFormer data.pkl root must be a state dictionary")
            return stack[0]
        if name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "TUPLE":
            if not marks:
                raise ValueError("unmatched TUPLE in data.pkl")
            m = marks.pop()
            val = tuple(stack[m:])
            del stack[m:]
            stack.append(val)
        elif name == "TUPLE1":
            stack.append((stack.pop(),))
        elif name == "TUPLE2":
            b, a = stack.pop(), stack.pop()
            stack.append((a, b))
        elif name == "TUPLE3":
            c, b, a = stack.pop(), stack.pop(), stack.pop()
            stack.append((a, b, c))
        elif name in ("BININT", "BININT1", "BININT2", "LONG1", "INT"):
            stack.append(int(arg))
        elif name == "NEWTRUE":
            stack.append(True)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "NONE":
            stack.append(None)
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            stack.append(str(arg))
        elif name in ("SHORT_BINBYTES", "BINBYTES"):
            stack.append(bytes(arg))
        elif name in ("GLOBAL", "STACK_GLOBAL"):
            if name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg or len(arg) > 256:
                    raise ValueError("invalid GLOBAL operand in RoFormer data.pkl")
                mod, sym = arg.split(" ", 1)
            else:
                if len(stack) < 2:
                    raise ValueError("underflow on STACK_GLOBAL in RoFormer data.pkl")
                sym, mod = stack.pop(), stack.pop()
                if (
                    not isinstance(mod, str)
                    or not isinstance(sym, str)
                    or len(mod) > 128
                    or len(sym) > 128
                ):
                    raise ValueError("invalid STACK_GLOBAL operand in RoFormer data.pkl")
            if (mod, sym) == ("collections", "OrderedDict"):
                stack.append(("GLOBAL", "OrderedDict"))
            elif (mod, sym) == ("torch._utils", "_rebuild_tensor_v2"):
                stack.append(("GLOBAL", "_rebuild_tensor_v2"))
            elif mod == "torch" and sym in _DTYPE_SPECS:
                stack.append(("STORAGE_TYPE", sym))
            else:
                raise ValueError("unsupported symbol in RoFormer data.pkl")
        elif name == "BINPERSID":
            pid = stack.pop()
            if (
                not isinstance(pid, tuple)
                or len(pid) < 5
                or pid[0] != "storage"
                or not isinstance(pid[1], tuple)
                or pid[1][0] != "STORAGE_TYPE"
                or not isinstance(pid[2], str)
                or "/" in pid[2]
                or "\\" in pid[2]
                or pid[2] in ("", ".", "..")
                or type(pid[4]) is not int
                or pid[4] < 0
            ):
                raise ValueError("invalid persistent storage descriptor in RoFormer data.pkl")
            stack.append(("STORAGE", pid[1][1], pid[2], pid[4]))
        elif name == "REDUCE":
            args = stack.pop()
            fn = stack.pop()
            if fn == ("GLOBAL", "OrderedDict"):
                if args != ():
                    raise ValueError("invalid OrderedDict arguments in RoFormer data.pkl")
                stack.append({})
            elif fn == ("GLOBAL", "_rebuild_tensor_v2"):
                if not isinstance(args, tuple) or len(args) not in (6, 7):
                    raise ValueError("invalid tensor rebuild arguments in RoFormer data.pkl")
                st, offset, shape, stride, req_grad, hooks = args[:6]
                extra_meta = args[6] if len(args) == 7 else None
                if (
                    not isinstance(st, tuple)
                    or st[0] != "STORAGE"
                    or type(offset) is not int
                    or offset < 0
                    or not isinstance(shape, tuple)
                    or not isinstance(stride, tuple)
                    or len(shape) != len(stride)
                    or any(type(d) is not int or d < 0 for d in shape)
                    or any(type(s) is not int or s < 0 for s in stride)
                    or not isinstance(req_grad, bool)
                    or not isinstance(hooks, dict)
                    or len(hooks) != 0
                    or (
                        extra_meta is not None
                        and (not isinstance(extra_meta, dict) or len(extra_meta) != 0)
                    )
                ):
                    raise ValueError("invalid tensor descriptor in RoFormer data.pkl")
                stack.append(
                    _ParsedTensorSpec(
                        dtype=st[1],
                        key=st[2],
                        storage_numel=st[3],
                        offset=offset,
                        shape=shape,
                        stride=stride,
                    )
                )
            else:
                raise ValueError("unsupported callable in RoFormer data.pkl")
        elif name == "SETITEM":
            v, k = stack.pop(), stack.pop()
            if not stack or not isinstance(stack[-1], dict) or not isinstance(k, str):
                raise ValueError("invalid SETITEM in RoFormer data.pkl")
            if k in stack[-1]:
                raise ValueError("duplicate key in RoFormer data.pkl")
            total_entries += 1
            stack[-1][k] = v
        elif name == "SETITEMS":
            if not marks:
                raise ValueError("unmatched SETITEMS in RoFormer data.pkl")
            m = marks.pop()
            items = stack[m:]
            del stack[m:]
            if len(items) % 2 != 0 or not stack or not isinstance(stack[-1], dict):
                raise ValueError("invalid SETITEMS target in RoFormer data.pkl")
            total_entries += len(items) // 2
            for i in range(0, len(items), 2):
                if not isinstance(items[i], str):
                    raise ValueError("non-string key in RoFormer data.pkl")
                if items[i] in stack[-1]:
                    raise ValueError("duplicate key in RoFormer data.pkl")
                stack[-1][items[i]] = items[i + 1]
        elif name == "APPEND":
            v = stack.pop()
            if not stack or not isinstance(stack[-1], list):
                raise ValueError("invalid APPEND target in RoFormer data.pkl")
            total_entries += 1
            stack[-1].append(v)
        elif name == "APPENDS":
            if not marks:
                raise ValueError("unmatched APPENDS in RoFormer data.pkl")
            m = marks.pop()
            items = stack[m:]
            del stack[m:]
            if not stack or not isinstance(stack[-1], list):
                raise ValueError("invalid APPENDS target in RoFormer data.pkl")
            total_entries += len(items)
            stack[-1].extend(items)
        elif name == "BUILD":
            state_arg = stack.pop()
            if (
                not stack
                or not isinstance(stack[-1], dict)
                or not isinstance(state_arg, dict)
                or not set(state_arg).issubset({"_metadata"})
            ):
                raise ValueError("unsupported BUILD target in RoFormer data.pkl")
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = stack[-1]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            if arg not in memo:
                raise ValueError("unknown memo reference in RoFormer data.pkl")
            stack.append(memo[arg])
        else:
            raise ValueError(f"unsupported pickle opcode in RoFormer data.pkl: {name}")
    raise ValueError("truncated RoFormer data.pkl without STOP opcode")


def _check_zip_eocd_bounds(handle) -> None:
    handle.seek(0)
    if handle.read(4) != b"PK\x03\x04":
        raise ValueError(
            "RoFormer pytorch_model.bin must start with a ZIP local file header at byte 0"
        )
    handle.seek(0, io.SEEK_END)
    file_size = handle.tell()
    if file_size < 22 or file_size > _MAX_TOTAL_STORAGE_BYTES + 64 * 1024 * 1024:
        raise ValueError("RoFormer pytorch_model.bin archive size is outside supported bounds")
    tail_len = min(file_size, 65633)
    tail_start = file_size - tail_len
    handle.seek(tail_start)
    tail = handle.read(tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail):
        raise ValueError("RoFormer pytorch_model.bin must be a standard PyTorch ZIP archive")
    _, disk_no, cd_disk, disk_entries, total_entries, cd_size, cd_offset, comment_len = (
        struct.unpack("<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22])
    )
    eocd_abs = tail_start + eocd_pos
    if disk_no != 0 or cd_disk != 0 or eocd_pos + 22 + comment_len != len(tail):
        raise ValueError("RoFormer pytorch_model.bin ZIP central directory exceeds bounds")

    eff_entries = int(total_entries)
    eff_cd_size = int(cd_size)
    eff_cd_offset = int(cd_offset)
    eff_cd_end = eocd_abs

    if eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07":
        _, loc_disk, z64_eocd_offset, total_disks = struct.unpack(
            "<4sIQI", tail[eocd_pos - 20 : eocd_pos]
        )
        if loc_disk != 0 or total_disks != 1 or z64_eocd_offset + 56 > eocd_abs - 20:
            raise ValueError("RoFormer pytorch_model.bin ZIP64 locator exceeds bounds")
        handle.seek(z64_eocd_offset)
        z64_hdr = handle.read(56)
        if len(z64_hdr) != 56 or z64_hdr[:4] != b"PK\x06\x06":
            raise ValueError("RoFormer pytorch_model.bin ZIP64 EOCD record is malformed")
        (
            _,
            z64_body_size,
            _,
            _,
            z64_disk,
            z64_cd_disk,
            z64_disk_entries,
            z64_total_entries,
            z64_cd_size,
            z64_cd_offset,
        ) = struct.unpack("<4sQHHIIQQQQ", z64_hdr)
        if z64_disk != 0 or z64_cd_disk != 0 or z64_disk_entries != z64_total_entries:
            raise ValueError("RoFormer pytorch_model.bin multi-disk ZIP64 is unsupported")
        if z64_body_size != 44 or int(z64_eocd_offset) + 56 != eocd_abs - 20:
            raise ValueError("RoFormer pytorch_model.bin ZIP64 EOCD layout is non-contiguous")
        eff_entries = int(z64_total_entries)
        eff_cd_size = int(z64_cd_size)
        eff_cd_offset = int(z64_cd_offset)
        eff_cd_end = int(z64_eocd_offset)
    elif (
        disk_entries != total_entries
        or total_entries == 0xFFFF
        or cd_size == 0xFFFFFFFF
        or cd_offset == 0xFFFFFFFF
    ):
        raise ValueError("RoFormer pytorch_model.bin missing required ZIP64 EOCD record")

    if (
        eff_entries <= 0
        or eff_entries > _MAX_ZIP_ENTRIES
        or eff_cd_size <= 0
        or eff_cd_size > _MAX_ZIP_CENTRAL_DIR_BYTES
        or eff_cd_offset < 0
        or eff_cd_offset + eff_cd_size != eff_cd_end
    ):
        raise ValueError("RoFormer pytorch_model.bin ZIP central directory exceeds bounds")

    # Verify actual central directory record count matches declared count before ZipFile parses it
    handle.seek(eff_cd_offset)
    cd_bytes = handle.read(eff_cd_size)
    if len(cd_bytes) != eff_cd_size:
        raise ValueError("RoFormer pytorch_model.bin truncated ZIP central directory")
    cd_pos = 0
    actual_cd_records = 0
    while cd_pos < eff_cd_size:
        if cd_pos + 46 > eff_cd_size or cd_bytes[cd_pos : cd_pos + 4] != b"PK\x01\x02":
            raise ValueError("RoFormer pytorch_model.bin corrupt ZIP central directory entry")
        fn_len, ex_len, cm_len = struct.unpack("<HHH", cd_bytes[cd_pos + 28 : cd_pos + 34])
        step = 46 + fn_len + ex_len + cm_len
        if cd_pos + step > eff_cd_size:
            raise ValueError("RoFormer pytorch_model.bin truncated ZIP central directory entry")
        actual_cd_records += 1
        if actual_cd_records > _MAX_ZIP_ENTRIES:
            raise ValueError("RoFormer pytorch_model.bin ZIP central directory exceeds bounds")
        cd_pos += step
    if actual_cd_records != eff_entries:
        raise ValueError("RoFormer pytorch_model.bin ZIP central directory entry count mismatch")
    handle.seek(0)


def _read_validated_archive_numpy(
    model_dir: Path, config: RoFormerConfigSpec, *, as_float32: bool
) -> dict[str, np.ndarray]:
    """Read pytorch_model.bin via pure-Python ZIP + opcode inspection without pickle/torch.load."""
    path = Path(model_dir) / "pytorch_model.bin"
    if not path.is_file():
        raise FileNotFoundError(f"RoFormer checkpoint requires pytorch_model.bin in {model_dir}")

    required = expected_weight_shapes(config)
    optional = {
        "cls.predictions.bias": (config.vocab_size,),
        "cls.predictions.decoder.weight": (config.vocab_size, config.embedding_size),
        "cls.predictions.decoder.bias": (config.vocab_size,),
    }
    expected_all = {**required, **optional}
    allowed_keys = set(expected_all)

    with path.open("rb") as handle:
        _check_zip_eocd_bounds(handle)
        with zipfile.ZipFile(handle, "r") as zf:
            info_list = zf.infolist()
            if not info_list or min(info.header_offset for info in info_list) != 0:
                raise ValueError("RoFormer pytorch_model.bin has leading bytes before first ZIP entry")
            infos: dict[str, zipfile.ZipInfo] = {}
            for info in info_list:
                if info.filename in infos:
                    raise ValueError(
                        f"RoFormer pytorch_model.bin contains duplicate archive entry: {info.filename}"
                    )
                if (
                    info.compress_type != zipfile.ZIP_STORED
                    or info.compress_size != info.file_size
                ):
                    raise ValueError(
                        f"RoFormer pytorch_model.bin entry {info.filename} must use uncompressed ZIP_STORED"
                    )
                infos[info.filename] = info
            pkl_names = [name for name in infos if name.endswith("/data.pkl") or name == "data.pkl"]
            if len(pkl_names) != 1:
                raise ValueError("RoFormer pytorch_model.bin must contain exactly one data.pkl header")
            pkl_name = pkl_names[0]
            prefix = pkl_name[: -len("data.pkl")]
            meta_bytes = 0
            total_data_bytes = 0
            for fname, info in infos.items():
                if prefix and not fname.startswith(prefix):
                    raise ValueError(
                        f"RoFormer pytorch_model.bin entry {fname} lies outside archive root {prefix}"
                    )
                if fname.startswith(f"{prefix}data/"):
                    if info.file_size < 0 or info.file_size > _MAX_TOTAL_STORAGE_BYTES:
                        raise ValueError("RoFormer checkpoint storage exceeds total byte budget")
                    total_data_bytes += info.file_size
                else:
                    if info.file_size < 0 or info.file_size > _MAX_META_ENTRY_BYTES:
                        raise ValueError(
                            f"RoFormer pytorch_model.bin metadata entry {fname} exceeds size bounds"
                        )
                    meta_bytes += info.file_size
            if meta_bytes > 2 * _MAX_META_ENTRY_BYTES:
                raise ValueError("RoFormer pytorch_model.bin total metadata exceeds size bounds")
            if total_data_bytes > _MAX_TOTAL_STORAGE_BYTES:
                raise ValueError("RoFormer checkpoint storage exceeds total byte budget")
            if infos[pkl_name].file_size <= 0 or infos[pkl_name].file_size > _MAX_META_ENTRY_BYTES:
                raise ValueError("RoFormer pytorch_model.bin data.pkl header exceeds size bounds")
            for fname in infos:
                if not fname.startswith(f"{prefix}data/") and fname != pkl_name:
                    _ = zf.read(fname)

            byteorder_name = f"{prefix}byteorder"
            if byteorder_name in infos and zf.read(byteorder_name).strip() != b"little":
                raise ValueError("RoFormer pytorch_model.bin must use little-endian storage")

            try:
                specs = _parse_data_pkl_opcodes(zf.read(pkl_name))
            except ValueError:
                raise
            except Exception as error:  # noqa: BLE001
                raise ValueError(f"invalid RoFormer pytorch_model.bin header: {error}") from error

            unexpected = sorted(set(specs) - allowed_keys)
            if unexpected:
                raise ValueError(f"unexpected RoFormer checkpoint tensors: {unexpected[:5]}")
            missing = sorted(set(required) - set(specs))
            if missing:
                raise ValueError(f"missing RoFormer checkpoint tensors: {missing[:5]}")
            if "cls.predictions.decoder.weight" not in specs and not config.tie_word_embeddings:
                raise ValueError(
                    "RoFormer cls.predictions.decoder.weight is missing with tie_word_embeddings=False"
                )
            if "cls.predictions.decoder.bias" not in specs and (
                not config.tie_word_embeddings or "cls.predictions.bias" not in specs
            ):
                raise ValueError("RoFormer checkpoint is missing cls.predictions.decoder.bias")

            seen_storages: dict[str, tuple[np.dtype, int, int]] = {}
            expected_storage_cap: dict[str, int] = {}
            dense_fp32_bytes = 0
            validated_specs: dict[str, _ParsedTensorSpec] = {}
            for name, meta in specs.items():
                expected_shape = expected_all[name]
                if not isinstance(meta, _ParsedTensorSpec) or meta.shape != expected_shape:
                    raise ValueError(f"RoFormer tensor {name} must have shape {expected_shape}")
                dtype_spec = _DTYPE_SPECS.get(meta.dtype)
                if dtype_spec is None:
                    raise ValueError(f"RoFormer tensor {name} has unsupported dtype {meta.dtype}")
                np_dtype, elem_bytes = dtype_spec
                numel = math.prod(expected_shape)
                dense_fp32_bytes += numel * 4
                if any(s * elem_bytes > sys.maxsize for s in meta.stride):
                    raise ValueError(f"RoFormer tensor {name} stride overflows platform index range")
                required_elems = (
                    meta.offset
                    if numel == 0
                    else meta.offset
                    + sum((d - 1) * s for d, s in zip(expected_shape, meta.stride, strict=True))
                    + 1
                )
                if required_elems > meta.storage_numel:
                    raise ValueError(f"RoFormer tensor {name} exceeds declared storage extent")
                blob_name = f"{prefix}data/{meta.key}"
                blob_info = infos.get(blob_name)
                byte_len = meta.storage_numel * elem_bytes
                if blob_info is None or blob_info.file_size != byte_len:
                    raise ValueError(f"RoFormer tensor {name} storage blob size mismatch")
                prev = seen_storages.get(meta.key)
                if prev is not None and prev != (np_dtype, elem_bytes, byte_len):
                    raise ValueError(f"RoFormer storage {meta.key} has conflicting dtype or size")
                seen_storages[meta.key] = (np_dtype, elem_bytes, byte_len)
                expected_storage_cap[meta.key] = expected_storage_cap.get(meta.key, 0) + max(
                    numel * elem_bytes, elem_bytes
                )
                validated_specs[name] = meta

            for key, (_, _, byte_len) in seen_storages.items():
                if byte_len > expected_storage_cap[key]:
                    raise ValueError("RoFormer storage exceeds expected tensor capacity")
            referenced_blobs = {f"{prefix}data/{key}" for key in seen_storages}
            actual_data_blobs = {fname for fname in infos if fname.startswith(f"{prefix}data/")}
            if actual_data_blobs != referenced_blobs:
                raise ValueError("RoFormer pytorch_model.bin contains unreferenced storage entries")
            if (
                dense_fp32_bytes > _MAX_TOTAL_STORAGE_BYTES
                or sum(v[2] for v in seen_storages.values()) > _MAX_TOTAL_STORAGE_BYTES
            ):
                raise ValueError("RoFormer checkpoint storage exceeds total byte budget")

            # Group validated tensor specs by storage key so each shared blob is read once,
            # copied into dense arrays, and released before reading the next storage key.
            specs_by_key: dict[str, list[tuple[str, _ParsedTensorSpec]]] = {}
            for name, spec in validated_specs.items():
                specs_by_key.setdefault(spec.key, []).append((name, spec))
            arrays: dict[str, np.ndarray] = {}
            for key, group in specs_by_key.items():
                np_dtype, elem_bytes, expected_bytes = seen_storages[key]
                raw_blob = zf.read(f"{prefix}data/{key}")
                if len(raw_blob) != expected_bytes:
                    raise ValueError(f"RoFormer storage {key} byte length mismatch")
                for name, spec in group:
                    view = np.ndarray(
                        shape=spec.shape,
                        dtype=np_dtype,
                        buffer=raw_blob,
                        offset=spec.offset * elem_bytes,
                        strides=tuple(s * elem_bytes for s in spec.stride),
                    )
                    arr = (
                        view.astype(np.float32, copy=True)
                        if as_float32
                        else np.array(view, copy=True)
                    )
                    if not np.isfinite(arr.astype(np.float32, copy=False)).all():
                        raise ValueError(f"RoFormer tensor {name} contains non-finite values")
                    arrays[name] = arr
                    del view
                del raw_blob
    return arrays


def _open_torch_checkpoint(model_dir: Path, config: RoFormerConfigSpec) -> dict[str, object]:
    """Return validated checkpoint tensors as CPU torch.Tensors without calling torch.load."""
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("RoFormer pytorch_model.bin loading requires torch") from error

    raw_arrays = _read_validated_archive_numpy(Path(model_dir), config, as_float32=True)
    return {name: torch.from_numpy(arr) for name, arr in raw_arrays.items()}


def load_weights(model_dir: str | Path, config: RoFormerConfigSpec) -> dict[str, np.ndarray]:
    state = _read_validated_archive_numpy(Path(model_dir), config, as_float32=True)
    required = expected_weight_shapes(config)
    weights = {name: state[name] for name in required}

    cls_bias = state.get("cls.predictions.bias")
    if "cls.predictions.decoder.weight" in state:
        weights["cls.predictions.decoder.weight"] = state["cls.predictions.decoder.weight"]
    elif config.tie_word_embeddings:
        weights["cls.predictions.decoder.weight"] = weights[
            "roformer.embeddings.word_embeddings.weight"
        ]
    else:
        raise ValueError(
            "RoFormer cls.predictions.decoder.weight is missing with tie_word_embeddings=False"
        )

    if "cls.predictions.decoder.bias" in state:
        weights["cls.predictions.decoder.bias"] = state["cls.predictions.decoder.bias"]
    elif config.tie_word_embeddings and cls_bias is not None:
        weights["cls.predictions.decoder.bias"] = cls_bias
    else:
        raise ValueError("RoFormer checkpoint is missing cls.predictions.decoder.bias")

    return weights
