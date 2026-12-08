# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and load RoFormer masked language model config, tokenizer files, and weights."""

from __future__ import annotations

import io
import json
import math
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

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


def _check_zip_eocd_bounds(handle) -> None:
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
            _,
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
        or eff_cd_offset + eff_cd_size > eff_cd_end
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


def _validate_archive_and_meta_tensors(handle, config: RoFormerConfigSpec) -> None:
    import torch

    _check_zip_eocd_bounds(handle)
    if not zipfile.is_zipfile(handle):
        raise ValueError("RoFormer pytorch_model.bin must be a PyTorch ZIP archive")
    handle.seek(0)
    required = expected_weight_shapes(config)
    optional = {
        "cls.predictions.bias": (config.vocab_size,),
        "cls.predictions.decoder.weight": (config.vocab_size, config.embedding_size),
        "cls.predictions.decoder.bias": (config.vocab_size,),
    }
    allowed_keys = set(required) | set(optional)

    with zipfile.ZipFile(handle, "r") as zf:
        info_list = zf.infolist()
        infos: dict[str, zipfile.ZipInfo] = {}
        for info in info_list:
            if info.filename in infos:
                raise ValueError(
                    f"RoFormer pytorch_model.bin contains duplicate archive entry: {info.filename}"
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

    # Inspect tensor metadata on PyTorch's zero-allocation 'meta' device with weights_only=True
    handle.seek(0)
    meta_state = torch.load(handle, map_location="meta", weights_only=True)
    if not isinstance(meta_state, dict):
        raise ValueError("RoFormer pytorch_model.bin header must map tensor names to tensors")
    unexpected = sorted(set(meta_state) - allowed_keys)
    if unexpected:
        raise ValueError(f"unexpected RoFormer checkpoint tensors: {unexpected[:5]}")
    missing = sorted(set(required) - set(meta_state))
    if missing:
        raise ValueError(f"missing RoFormer checkpoint tensors: {missing[:5]}")
    if "cls.predictions.decoder.weight" not in meta_state and not config.tie_word_embeddings:
        raise ValueError(
            "RoFormer cls.predictions.decoder.weight is missing with tie_word_embeddings=False"
        )
    if "cls.predictions.decoder.bias" not in meta_state and (
        not config.tie_word_embeddings or "cls.predictions.bias" not in meta_state
    ):
        raise ValueError("RoFormer checkpoint is missing cls.predictions.decoder.bias")

    expected_all = {**required, **optional}
    seen_storages: dict[int, int] = {}
    expected_storage_cap: dict[int, int] = {}
    dense_fp32_bytes = 0
    for name, tensor in meta_state.items():
        expected_shape = expected_all[name]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_shape:
            raise ValueError(f"RoFormer tensor {name} must have shape {expected_shape}")
        if tensor.layout != torch.strided or tensor.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(f"RoFormer tensor {name} has unsupported dtype {tensor.dtype}")
        elem_bytes = tensor.element_size()
        numel = math.prod(expected_shape)
        dense_fp32_bytes += numel * 4
        strides = tensor.stride()
        offset = int(tensor.storage_offset())
        if offset < 0 or any(s < 0 for s in strides):
            raise ValueError(f"RoFormer tensor {name} has negative offset or stride")
        required_elems = (
            offset
            if numel == 0
            else offset + sum((d - 1) * s for d, s in zip(expected_shape, strides, strict=True)) + 1
        )
        ustorage = tensor.untyped_storage()
        storage_bytes = int(ustorage.nbytes())
        if required_elems * elem_bytes > storage_bytes:
            raise ValueError(f"RoFormer tensor {name} exceeds declared storage extent")
        sid = int(ustorage._cdata)
        seen_storages[sid] = storage_bytes
        expected_storage_cap[sid] = expected_storage_cap.get(sid, 0) + max(
            numel * elem_bytes, elem_bytes
        )

    for sid, byte_len in seen_storages.items():
        if byte_len > expected_storage_cap[sid]:
            raise ValueError("RoFormer storage exceeds expected tensor capacity")
    if dense_fp32_bytes > _MAX_TOTAL_STORAGE_BYTES or sum(seen_storages.values()) > _MAX_TOTAL_STORAGE_BYTES:
        raise ValueError("RoFormer checkpoint storage exceeds total byte budget")


def _require_safe_torch_version(torch_mod) -> None:
    raw_ver = str(getattr(torch_mod, "__version__", ""))
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?", raw_ver)
    if match is None:
        raise RuntimeError(
            f"RoFormer pytorch_model.bin loading requires a release PyTorch build; got {raw_ver!r}"
        )
    ver = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if ver < (2, 10, 0) or ver[:2] == (2, 14):
        raise RuntimeError(
            f"RoFormer pytorch_model.bin loading requires a patched release PyTorch (>=2.10.0, excluding 2.14.x); got {raw_ver}"
        )


def _open_torch_checkpoint(model_dir: Path, config: RoFormerConfigSpec) -> dict[str, object]:
    """Open the family's required pytorch_model.bin checkpoint once and validate its metadata."""
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError("RoFormer pytorch_model.bin loading requires torch") from error

    _require_safe_torch_version(torch)

    path = Path(model_dir) / "pytorch_model.bin"
    if not path.is_file():
        raise FileNotFoundError(f"RoFormer checkpoint requires pytorch_model.bin in {model_dir}")
    with path.open("rb") as handle:
        _validate_archive_and_meta_tensors(handle, config)
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("RoFormer pytorch_model.bin must contain a state dictionary")
    return state


def load_weights(model_dir: str | Path, config: RoFormerConfigSpec) -> dict[str, np.ndarray]:
    import torch

    state = _open_torch_checkpoint(Path(model_dir), config)
    required = expected_weight_shapes(config)
    optional = {
        "cls.predictions.bias": (config.vocab_size,),
        "cls.predictions.decoder.weight": (config.vocab_size, config.embedding_size),
        "cls.predictions.decoder.bias": (config.vocab_size,),
    }
    allowed_keys = set(required) | set(optional)
    unexpected = sorted(set(state) - allowed_keys)
    if unexpected:
        raise ValueError(f"unexpected RoFormer checkpoint tensors: {unexpected[:5]}")

    def read_tensor(name: str, shape: tuple[int, ...]) -> np.ndarray:
        raw = state.get(name)
        if not isinstance(raw, torch.Tensor) or tuple(raw.shape) != shape:
            raise ValueError(f"RoFormer tensor {name} must have shape {shape}")
        if raw.layout != torch.strided or raw.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(f"RoFormer tensor {name} has unsupported layout or dtype {raw.dtype}")
        array = raw.detach().to(dtype=torch.float32).contiguous().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"RoFormer tensor {name} contains non-finite values")
        return array

    weights = {name: read_tensor(name, shape) for name, shape in required.items()}

    if "cls.predictions.bias" in state:
        cls_bias = read_tensor("cls.predictions.bias", (config.vocab_size,))
    else:
        cls_bias = None

    if "cls.predictions.decoder.weight" in state:
        weights["cls.predictions.decoder.weight"] = read_tensor(
            "cls.predictions.decoder.weight", (config.vocab_size, config.embedding_size)
        )
    elif config.tie_word_embeddings:
        weights["cls.predictions.decoder.weight"] = weights[
            "roformer.embeddings.word_embeddings.weight"
        ]
    else:
        raise ValueError(
            "RoFormer cls.predictions.decoder.weight is missing with tie_word_embeddings=False"
        )

    if "cls.predictions.decoder.bias" in state:
        weights["cls.predictions.decoder.bias"] = read_tensor(
            "cls.predictions.decoder.bias", (config.vocab_size,)
        )
    elif config.tie_word_embeddings and cls_bias is not None:
        weights["cls.predictions.decoder.bias"] = cls_bias
    else:
        raise ValueError("RoFormer checkpoint is missing cls.predictions.decoder.bias")

    return weights
