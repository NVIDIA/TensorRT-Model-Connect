# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate RoCBert pytorch_model.bin checkpoints with bounded pure-data parsers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import io
from pathlib import Path
import pickletools
import re
import struct
import zlib

import numpy as np

from .config import RoCBertConfig

_LAYER_RE = re.compile(r"^roc_bert\.encoder\.layer\.(\d+)\.")
_STORAGE_KEY_RE = re.compile(r"^[0-9]+\Z")
_MAX_PKL_BYTES = 4 * 1024 * 1024
_MAX_PKL_OPS = 100000
_MAX_STACK_DEPTH = 4096
_MAX_MEMO_INDEX = 65536
_MAX_ZIP_ENTRIES = 8192
_MAX_CENTRAL_DIR_BYTES = 4 * 1024 * 1024
_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
_IGNORED_INT_BUFFERS = frozenset(
    {
        "roc_bert.embeddings.position_ids",
        "roc_bert.embeddings.token_type_ids",
    }
)


@dataclass(frozen=True)
class _ArchiveMember:
    name: str
    flags: int
    size: int
    crc32: int
    header_offset: int
    limit_offset: int


@dataclass(frozen=True)
class _StorageTag:
    dtype_name: str
    itemsize: int


@dataclass(frozen=True)
class _StorageMeta:
    key: str
    dtype_name: str
    itemsize: int
    numel: int


@dataclass(frozen=True)
class _TensorMeta:
    storage: _StorageMeta
    storage_offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


class _Mark:
    pass


_MARK = _Mark()
_STORAGE_TAGS: dict[tuple[str, str], _StorageTag] = {
    ("torch", "FloatStorage"): _StorageTag("float32", 4),
    ("torch", "HalfStorage"): _StorageTag("float16", 2),
    ("torch", "BFloat16Storage"): _StorageTag("bfloat16", 2),
    ("torch", "DoubleStorage"): _StorageTag("float64", 8),
    ("torch", "LongStorage"): _StorageTag("int64", 8),
    ("torch", "IntStorage"): _StorageTag("int32", 4),
}


def _rebuild_meta_tensor(
    storage: object,
    storage_offset: object,
    size: object,
    stride: object,
    requires_grad: object = False,
    backward_hooks: object = None,
    metadata: object = None,
) -> _TensorMeta:
    del requires_grad, backward_hooks, metadata
    if (
        not isinstance(storage, _StorageMeta)
        or type(storage_offset) is not int
        or storage_offset < 0
    ):
        raise ValueError("Invalid tensor storage descriptor in RoCBert pytorch_model.bin")
    if (
        not isinstance(size, tuple)
        or len(size) > 8
        or not all(type(d) is int and d >= 0 for d in size)
    ):
        raise ValueError("Invalid tensor shape in RoCBert pytorch_model.bin")
    if (
        not isinstance(stride, tuple)
        or len(stride) != len(size)
        or not all(type(s) is int and s >= 0 for s in stride)
    ):
        raise ValueError("Invalid tensor stride in RoCBert pytorch_model.bin")
    return _TensorMeta(
        storage=storage,
        storage_offset=storage_offset,
        size=size,
        stride=stride,
    )


def _resolve_global(module: str, name: str) -> object:
    if (module, name) == ("collections", "OrderedDict"):
        return OrderedDict
    if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
        return _rebuild_meta_tensor
    if (module, name) in _STORAGE_TAGS:
        return _STORAGE_TAGS[(module, name)]
    raise ValueError(f"Disallowed pickle global in RoCBert checkpoint: {module}.{name}")


def _resolve_persistent_id(pid: object) -> _StorageMeta:
    if (
        not isinstance(pid, tuple)
        or len(pid) != 5
        or pid[0] != "storage"
        or not isinstance(pid[1], _StorageTag)
        or not isinstance(pid[2], str)
        or not _STORAGE_KEY_RE.match(pid[2])
        or not isinstance(pid[3], str)
        or type(pid[4]) is not int
        or pid[4] < 0
    ):
        raise ValueError("Invalid persistent storage reference in RoCBert checkpoint")
    tag = pid[1]
    return _StorageMeta(key=pid[2], dtype_name=tag.dtype_name, itemsize=tag.itemsize, numel=pid[4])


def _check_tuple_items(items: list[object]) -> tuple[object, ...]:
    if len(items) > 16:
        raise ValueError("Tuple length exceeds metadata bound in RoCBert checkpoint")
    for item in items:
        if isinstance(item, tuple):
            if len(item) > 8 or not all(type(x) is int for x in item):
                raise ValueError("Nested non-shape tuple is disallowed in RoCBert checkpoint")
        elif not isinstance(
            item, (int, bool, str, _StorageTag, _StorageMeta, OrderedDict, dict, type(None))
        ):
            raise ValueError("Unsupported tuple element in RoCBert checkpoint metadata")
    return tuple(items)


def _validate_ordered_dict_build_state(target: object, state: object, remaining_budget: int) -> int:
    """Accept only standard PyTorch state_dict({'_metadata': ...}) BUILD payloads and discard them."""
    if not isinstance(target, OrderedDict) or type(state) is not dict:
        raise ValueError("Disallowed BUILD target or state type in RoCBert pytorch_model.bin")
    if set(state.keys()) - {"_metadata"}:
        raise ValueError("Disallowed BUILD attribute keys in RoCBert pytorch_model.bin")
    if "_metadata" in state:
        meta = state["_metadata"]
        if not isinstance(meta, (dict, OrderedDict)) or len(meta) > remaining_budget:
            raise ValueError("Invalid state_dict _metadata mapping in RoCBert pytorch_model.bin")
        for mkey, mval in meta.items():
            remaining_budget -= 1
            if (
                remaining_budget < 0
                or type(mkey) is not str
                or len(mkey) > 256
                or type(mval) is not dict
                or len(mval) > 16
                or not all(
                    type(k) is str and len(k) <= 64 and isinstance(v, (int, bool, str))
                    for k, v in mval.items()
                )
            ):
                raise ValueError("Invalid state_dict _metadata entry in RoCBert pytorch_model.bin")
    return remaining_budget


def _insert_state_entry(target: object, key: object, val: object) -> None:
    if not isinstance(target, (dict, OrderedDict)):
        raise ValueError("SETITEM target must be a dict in RoCBert checkpoint")
    if type(key) is not str or len(key) > 256:
        raise ValueError("State-dict keys in RoCBert checkpoint must be short strings")
    if key in target:
        raise ValueError(f"Duplicate state-dict key in RoCBert checkpoint: {key!r}")
    if len(target) >= _MAX_ZIP_ENTRIES:
        raise ValueError("State-dict entry count exceeds bound in RoCBert checkpoint")
    target[key] = val


def _parse_state_metadata_pickle(raw_pkl: bytes) -> dict[str, _TensorMeta]:
    """Evaluate PyTorch state_dict metadata without invoking CPython's pickle.Unpickler."""
    stack: list[object] = []
    memo: dict[int, object] = {}
    op_count = 0
    build_calls = 0
    build_budget = _MAX_ZIP_ENTRIES

    def pop_mark() -> list[object]:
        for pos in range(len(stack) - 1, -1, -1):
            if stack[pos] is _MARK:
                items = stack[pos + 1 :]
                del stack[pos:]
                return items
        raise ValueError("Unmatched MARK in RoCBert pytorch_model.bin")

    try:
        for op, arg, _pos in pickletools.genops(raw_pkl):
            op_count += 1
            if op_count > _MAX_PKL_OPS:
                raise ValueError("Pickle opcode count exceeds metadata bound")
            name = op.name
            if name in ("PROTO", "FRAME"):
                continue
            if name == "STOP":
                if len(stack) != 1 or not isinstance(stack[0], (dict, OrderedDict)):
                    raise ValueError("RoCBert pytorch_model.bin must decode to a single dict")
                return dict(stack[0])
            if name == "MARK":
                stack.append(_MARK)
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "NONE":
                stack.append(None)
            elif name == "NEWTRUE":
                stack.append(True)
            elif name == "NEWFALSE":
                stack.append(False)
            elif name in ("INT", "BININT", "BININT1", "BININT2", "LONG1"):
                if type(arg) is not int:
                    raise ValueError("Non-integer pickle int argument")
                stack.append(arg)
            elif name in ("UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"):
                if not isinstance(arg, str) or len(arg) > 256:
                    raise ValueError("Pickle string exceeds 256-character metadata bound")
                stack.append(arg)
            elif name == "GLOBAL":
                mod, _, attr = str(arg).partition(" ")
                stack.append(_resolve_global(mod, attr))
            elif name == "STACK_GLOBAL":
                attr = stack.pop()
                mod = stack.pop()
                if type(mod) is not str or type(attr) is not str:
                    raise ValueError("Invalid STACK_GLOBAL operands")
                stack.append(_resolve_global(mod, attr))
            elif name == "TUPLE":
                stack.append(_check_tuple_items(pop_mark()))
            elif name == "TUPLE1":
                stack.append(_check_tuple_items([stack.pop()]))
            elif name == "TUPLE2":
                b, a = stack.pop(), stack.pop()
                stack.append(_check_tuple_items([a, b]))
            elif name == "TUPLE3":
                c, b, a = stack.pop(), stack.pop(), stack.pop()
                stack.append(_check_tuple_items([a, b, c]))
            elif name == "BINPERSID":
                stack.append(_resolve_persistent_id(stack.pop()))
            elif name == "REDUCE":
                args = stack.pop()
                fn = stack.pop()
                if not isinstance(args, tuple):
                    raise ValueError("REDUCE requires tuple arguments")
                if fn is OrderedDict:
                    if args != ():
                        raise ValueError("OrderedDict constructor accepts empty args only")
                    stack.append(OrderedDict())
                elif fn is _rebuild_meta_tensor:
                    stack.append(_rebuild_meta_tensor(*args))
                else:
                    raise ValueError("Disallowed REDUCE target in RoCBert checkpoint")
            elif name == "SETITEM":
                val = stack.pop()
                key = stack.pop()
                _insert_state_entry(stack[-1], key, val)
            elif name == "SETITEMS":
                items = pop_mark()
                if len(items) % 2 != 0:
                    raise ValueError("Odd item count in SETITEMS")
                target = stack[-1]
                for i in range(0, len(items), 2):
                    _insert_state_entry(target, items[i], items[i + 1])
            elif name == "BUILD":
                build_calls += 1
                if build_calls > 1:
                    raise ValueError(
                        "Repeated BUILD opcodes are not permitted in RoCBert pytorch_model.bin"
                    )
                state = stack.pop()
                if not stack or stack[-1] is not stack[0]:
                    raise ValueError(
                        "BUILD must target only top-level state_dict in pytorch_model.bin"
                    )
                build_budget = _validate_ordered_dict_build_state(stack[-1], state, build_budget)
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                idx = int(arg)
                if not (0 <= idx <= _MAX_MEMO_INDEX) or not stack:
                    raise ValueError(
                        f"Pickle memo index {idx} exceeds bound {_MAX_MEMO_INDEX} in pytorch_model.bin"
                    )
                memo[idx] = stack[-1]
            elif name == "MEMOIZE":
                idx = len(memo)
                if idx > _MAX_MEMO_INDEX or not stack:
                    raise ValueError("Pickle MEMOIZE count exceeds bound")
                memo[idx] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                idx = int(arg)
                if idx not in memo:
                    raise ValueError(f"Unknown pickle memo index {idx}")
                stack.append(memo[idx])
            else:
                raise ValueError(f"Disallowed pickle opcode {name} in RoCBert pytorch_model.bin")

            if len(stack) > _MAX_STACK_DEPTH:
                raise ValueError("Pickle stack depth exceeds metadata bound")
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            f"Malformed pickle stream in RoCBert pytorch_model.bin: {error}"
        ) from error
    raise ValueError("Truncated pickle stream in RoCBert pytorch_model.bin")


def _parse_zip64_extra(
    extra: bytes, comp_size: int, uncomp_size: int, offset: int
) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        header_id, block_len = struct.unpack_from("<HH", extra, pos)
        pos += 4
        if pos + block_len > len(extra):
            raise ValueError("Truncated extra field in pytorch_model.bin central directory")
        if header_id == 0x0001:
            block = extra[pos : pos + block_len]
            bpos = 0
            if uncomp_size == 0xFFFFFFFF:
                if bpos + 8 > len(block):
                    raise ValueError("Truncated ZIP64 uncompressed size")
                (uncomp_size,) = struct.unpack_from("<Q", block, bpos)
                bpos += 8
            if comp_size == 0xFFFFFFFF:
                if bpos + 8 > len(block):
                    raise ValueError("Truncated ZIP64 compressed size")
                (comp_size,) = struct.unpack_from("<Q", block, bpos)
                bpos += 8
            if offset == 0xFFFFFFFF:
                if bpos + 8 > len(block):
                    raise ValueError("Truncated ZIP64 header offset")
                (offset,) = struct.unpack_from("<Q", block, bpos)
        pos += block_len
    return comp_size, uncomp_size, offset


def _read_stored_zip_index(handle: io.BufferedReader) -> dict[str, _ArchiveMember]:
    """Single canonical ZIP_STORED directory parser without CPython zipfile.ZipFile."""
    handle.seek(0, io.SEEK_END)
    file_size = handle.tell()
    if file_size < 22:
        raise ValueError("RoCBert pytorch_model.bin must use PyTorch zip serialization format")
    if file_size > _MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"RoCBert pytorch_model.bin ({file_size} bytes) exceeds {_MAX_ARCHIVE_BYTES}-byte limit"
        )
    tail_len = min(file_size, 22 + 65535 + 64)
    handle.seek(file_size - tail_len)
    tail = handle.read(tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail):
        raise ValueError("RoCBert pytorch_model.bin must use PyTorch zip serialization format")
    (
        disk,
        cd_disk,
        disk_entries,
        total_entries,
        cd_size,
        cd_offset,
        comment_len,
    ) = struct.unpack_from("<HHHHIIH", tail, eocd_pos + 4)
    if eocd_pos + 22 + comment_len != len(tail) or disk != 0 or cd_disk != 0:
        raise ValueError("Malformed ZIP end-of-central-directory record in pytorch_model.bin")

    has_z64_loc = eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07"
    needs_z64 = (
        disk_entries == 0xFFFF
        or total_entries == 0xFFFF
        or cd_size == 0xFFFFFFFF
        or cd_offset == 0xFFFFFFFF
    )
    if needs_z64 and not has_z64_loc:
        raise ValueError("Missing ZIP64 locator in pytorch_model.bin")
    if has_z64_loc:
        loc_disk, z64_offset, total_disks = struct.unpack_from("<IQI", tail, eocd_pos - 16)
        if loc_disk != 0 or total_disks not in (0, 1) or z64_offset + 56 > file_size:
            raise ValueError("Invalid ZIP64 locator in pytorch_model.bin")
        handle.seek(z64_offset)
        z64 = handle.read(56)
        if len(z64) != 56 or z64[:4] != b"PK\x06\x06":
            raise ValueError("Malformed ZIP64 end-of-central-directory in pytorch_model.bin")
        z64_disk_entries, z64_total, z64_cd_size, z64_cd_offset = struct.unpack_from(
            "<QQQQ", z64, 24
        )
        if (
            z64_disk_entries != z64_total
            or (total_entries != 0xFFFF and total_entries != z64_total)
            or (cd_size != 0xFFFFFFFF and cd_size != z64_cd_size)
            or (cd_offset != 0xFFFFFFFF and cd_offset != z64_cd_offset)
        ):
            raise ValueError("Inconsistent ZIP64 central-directory header in pytorch_model.bin")
        total_entries, cd_size, cd_offset = z64_total, z64_cd_size, z64_cd_offset
    elif disk_entries != total_entries:
        raise ValueError("Multi-disk ZIP archives are not supported for pytorch_model.bin")

    if total_entries == 0 or total_entries > _MAX_ZIP_ENTRIES:
        raise ValueError(
            f"RoCBert pytorch_model.bin ZIP entry count ({total_entries}) outside [1, {_MAX_ZIP_ENTRIES}]"
        )
    if cd_size > _MAX_CENTRAL_DIR_BYTES or cd_offset + cd_size > file_size:
        raise ValueError(
            f"RoCBert pytorch_model.bin central directory ({cd_size} bytes) exceeds allowed bound"
        )

    handle.seek(cd_offset)
    cd_buf = handle.read(cd_size)
    if len(cd_buf) != cd_size:
        raise ValueError("Truncated central directory in pytorch_model.bin")

    members: dict[str, _ArchiveMember] = {}
    pos = 0
    for _ in range(total_entries):
        if pos + 46 > len(cd_buf) or cd_buf[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError("Malformed central-directory entry in pytorch_model.bin")
        (
            _vmade,
            _vneed,
            flags,
            compress_method,
            _mtime,
            _mdate,
            crc,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            fcomment_len,
            _disk_start,
            _iattr,
            _eattr,
            lh_offset,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_buf, pos + 4)
        pos += 46
        end_meta = pos + fname_len + extra_len + fcomment_len
        if end_meta > len(cd_buf):
            raise ValueError("Truncated central-directory filename/extra in pytorch_model.bin")
        if compress_method != 0:
            raise ValueError(
                f"RoCBert pytorch_model.bin requires uncompressed ZIP_STORED entries, got method={compress_method}"
            )
        if flags & 0x0001:
            raise ValueError("Encrypted ZIP entries are not supported in pytorch_model.bin")
        raw_name = cd_buf[pos : pos + fname_len]
        extra = cd_buf[pos + fname_len : pos + fname_len + extra_len]
        pos = end_meta
        try:
            name = raw_name.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Non-UTF-8 entry name in pytorch_model.bin") from error
        parts = name.split("/")
        if not name or name.startswith("/") or ".." in parts or "\\" in name or "\x00" in name:
            raise ValueError(f"Unsafe archive entry path in pytorch_model.bin: {name!r}")
        comp_size, uncomp_size, lh_offset = _parse_zip64_extra(
            extra, comp_size, uncomp_size, lh_offset
        )
        if comp_size != uncomp_size or lh_offset + 30 + uncomp_size > cd_offset:
            raise ValueError(f"Invalid stored entry bounds for {name!r} in pytorch_model.bin")
        if name in members:
            raise ValueError(f"Duplicate archive entry {name!r} in pytorch_model.bin")
        members[name] = _ArchiveMember(
            name=name,
            flags=flags,
            size=uncomp_size,
            crc32=crc,
            header_offset=lh_offset,
            limit_offset=cd_offset,
        )

    if pos != len(cd_buf):
        raise ValueError("Trailing bytes in pytorch_model.bin central directory")

    ordered = sorted(members.values(), key=lambda m: m.header_offset)
    bounded: dict[str, _ArchiveMember] = {}
    for idx, cur in enumerate(ordered):
        limit = ordered[idx + 1].header_offset if idx + 1 < len(ordered) else cd_offset
        if cur.header_offset + 30 + len(cur.name.encode("utf-8")) + cur.size > limit:
            raise ValueError(
                f"Overlapping or out-of-bounds local record for {cur.name!r} in pytorch_model.bin"
            )
        bounded[cur.name] = _ArchiveMember(
            name=cur.name,
            flags=cur.flags,
            size=cur.size,
            crc32=cur.crc32,
            header_offset=cur.header_offset,
            limit_offset=limit,
        )
    return bounded


def _read_stored_member(handle: io.BufferedReader, member: _ArchiveMember, max_bytes: int) -> bytes:
    if member.size > max_bytes:
        raise ValueError(
            f"RoCBert archive member {member.name!r} ({member.size} bytes) exceeds {max_bytes}-byte bound"
        )
    handle.seek(member.header_offset)
    lh = handle.read(30)
    if len(lh) != 30 or lh[:4] != b"PK\x03\x04":
        raise ValueError(f"Malformed local header for {member.name!r} in pytorch_model.bin")
    _ver, l_flags, method, _mt, _md, l_crc, l_csz, l_usz, fn_len, ex_len = struct.unpack_from(
        "<HHHHHIIIHH", lh, 4
    )
    if method != 0:
        raise ValueError(f"Local header for {member.name!r} is not ZIP_STORED")
    if l_flags != member.flags:
        raise ValueError(
            f"Local/central general-purpose flags mismatch for {member.name!r} in pytorch_model.bin"
        )
    expected_name = member.name.encode("utf-8")
    if fn_len != len(expected_name):
        raise ValueError(
            f"Local/central filename length mismatch for {member.name!r} in pytorch_model.bin"
        )
    data_offset = member.header_offset + 30 + fn_len + ex_len
    end_payload = data_offset + member.size
    if end_payload > member.limit_offset:
        raise ValueError(
            f"Local record for {member.name!r} extends past member boundary in pytorch_model.bin"
        )
    local_name = handle.read(fn_len)
    if local_name != expected_name:
        raise ValueError(
            f"Local/central filename mismatch for {member.name!r} in pytorch_model.bin"
        )
    local_extra = handle.read(ex_len)
    if len(local_extra) != ex_len:
        raise ValueError(f"Truncated local extra field for {member.name!r} in pytorch_model.bin")
    if l_csz == 0xFFFFFFFF or l_usz == 0xFFFFFFFF:
        l_csz, l_usz, _unused_off = _parse_zip64_extra(local_extra, l_csz, l_usz, 0)
        if l_csz == 0xFFFFFFFF or l_usz == 0xFFFFFFFF:
            raise ValueError(
                f"Missing local ZIP64 size extra field for {member.name!r} in pytorch_model.bin"
            )
    if (l_flags & 0x0008) == 0:
        if l_crc != member.crc32 or l_csz != member.size or l_usz != member.size:
            raise ValueError(
                f"Local/central header mismatch for {member.name!r} in pytorch_model.bin"
            )
    elif (
        l_crc not in (0, member.crc32)
        or l_csz not in (0, member.size)
        or l_usz
        not in (
            0,
            member.size,
        )
    ):
        raise ValueError(
            f"Inconsistent streaming local header for {member.name!r} in pytorch_model.bin"
        )
    handle.seek(data_offset)
    payload = handle.read(member.size)
    if len(payload) != member.size:
        raise ValueError(f"Truncated payload for {member.name!r} in pytorch_model.bin")
    if (l_flags & 0x0008) != 0:
        rem = member.limit_offset - end_payload
        if rem < 12:
            raise ValueError(
                f"Missing streaming data descriptor for {member.name!r} in pytorch_model.bin"
            )
        dd_raw = handle.read(min(rem, 24))
        has_sig = dd_raw[:4] == b"PK\x07\x08"
        dd_off = 4 if has_sig else 0
        if rem >= dd_off + 20 and (member.size >= 0xFFFFFFFF or rem == dd_off + 20):
            dd_crc, dd_csz, dd_usz = struct.unpack_from("<IQQ", dd_raw, dd_off)
        elif len(dd_raw) >= dd_off + 12:
            dd_crc, dd_csz, dd_usz = struct.unpack_from("<III", dd_raw, dd_off)
        else:
            raise ValueError(
                f"Truncated streaming data descriptor for {member.name!r} in pytorch_model.bin"
            )
        if dd_crc != member.crc32 or dd_csz != member.size or dd_usz != member.size:
            raise ValueError(
                f"Streaming data-descriptor mismatch for {member.name!r} in pytorch_model.bin"
            )
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != member.crc32:
        if member.size > 0 and member.crc32 == 0:
            raise ValueError(
                f"Archive member {member.name!r} in pytorch_model.bin omits recorded CRC-32 checksum"
            )
        raise ValueError(
            f"CRC-32 checksum mismatch for {member.name!r} in pytorch_model.bin "
            f"(actual 0x{actual_crc:08x}, expected 0x{member.crc32:08x})"
        )
    return payload


def _expected_shapes(cfg: RoCBertConfig) -> dict[str, tuple[int, ...]]:
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    expected: dict[str, tuple[int, ...]] = {
        "roc_bert.embeddings.word_embeddings.weight": (cfg.vocab_size, h),
        "roc_bert.embeddings.pronunciation_embed.weight": (
            cfg.pronunciation_vocab_size,
            cfg.pronunciation_embed_dim,
        ),
        "roc_bert.embeddings.shape_embed.weight": (cfg.shape_vocab_size, cfg.shape_embed_dim),
        "roc_bert.embeddings.position_embeddings.weight": (cfg.max_position_embeddings, h),
        "roc_bert.embeddings.token_type_embeddings.weight": (cfg.type_vocab_size, h),
        "roc_bert.embeddings.LayerNorm.weight": (h,),
        "roc_bert.embeddings.LayerNorm.bias": (h,),
        "roc_bert.pooler.dense.weight": (h, h),
        "roc_bert.pooler.dense.bias": (h,),
        "cls.predictions.transform.dense.weight": (h, h),
        "cls.predictions.transform.dense.bias": (h,),
        "cls.predictions.transform.LayerNorm.weight": (h,),
        "cls.predictions.transform.LayerNorm.bias": (h,),
    }
    if cfg.tie_word_embeddings:
        expected["cls.predictions.bias"] = (cfg.vocab_size,)
    else:
        expected["cls.predictions.decoder.weight"] = (cfg.vocab_size, h)
        expected["cls.predictions.decoder.bias"] = (cfg.vocab_size,)
    if cfg.concat_input:
        expected["roc_bert.embeddings.map_inputs_layer.weight"] = (h, cfg.concat_dim)
        expected["roc_bert.embeddings.map_inputs_layer.bias"] = (h,)

    for idx in range(cfg.num_hidden_layers):
        prefix = f"roc_bert.encoder.layer.{idx}"
        for proj in ("query", "key", "value"):
            expected[f"{prefix}.attention.self.{proj}.weight"] = (h, h)
            expected[f"{prefix}.attention.self.{proj}.bias"] = (h,)
        expected[f"{prefix}.attention.output.dense.weight"] = (h, h)
        expected[f"{prefix}.attention.output.dense.bias"] = (h,)
        expected[f"{prefix}.attention.output.LayerNorm.weight"] = (h,)
        expected[f"{prefix}.attention.output.LayerNorm.bias"] = (h,)
        expected[f"{prefix}.intermediate.dense.weight"] = (inter, h)
        expected[f"{prefix}.intermediate.dense.bias"] = (inter,)
        expected[f"{prefix}.output.dense.weight"] = (h, inter)
        expected[f"{prefix}.output.dense.bias"] = (h,)
        expected[f"{prefix}.output.LayerNorm.weight"] = (h,)
        expected[f"{prefix}.output.LayerNorm.bias"] = (h,)
    return expected


def _is_c_contiguous(size: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    expected = 1
    for dim, step in zip(reversed(size), reversed(stride)):
        if dim > 1 and step != expected:
            return False
        expected *= max(1, dim)
    return True


def _validate_archive_and_metadata(
    handle: io.BufferedReader, members: dict[str, _ArchiveMember], cfg: RoCBertConfig
) -> tuple[str, dict[str, _TensorMeta]]:
    pkl_candidates = [
        m for m in members.values() if m.name == "data.pkl" or m.name.endswith("/data.pkl")
    ]
    if len(pkl_candidates) != 1:
        raise ValueError("RoCBert pytorch_model.bin must contain exactly one data.pkl entry")
    pkl_member = pkl_candidates[0]
    prefix = pkl_member.name[: -len("data.pkl")]

    if f"{prefix}byteorder" in members:
        order = _read_stored_member(handle, members[f"{prefix}byteorder"], 16).strip()
        if order != b"little":
            raise ValueError(f"Unsupported pytorch_model.bin byteorder: {order!r}")

    raw_pkl = _read_stored_member(handle, pkl_member, _MAX_PKL_BYTES)
    meta_state = _parse_state_metadata_pickle(raw_pkl)

    filtered_keys: list[str] = []
    for key, meta in meta_state.items():
        if not isinstance(key, str) or not isinstance(meta, _TensorMeta):
            raise ValueError(f"RoCBert checkpoint entry {key!r} is not a strided dense tensor")
        if key in _IGNORED_INT_BUFFERS:
            if meta.storage.dtype_name not in ("int32", "int64") or meta.size != (
                1,
                cfg.max_position_embeddings,
            ):
                raise ValueError(
                    f"RoCBert checkpoint buffer {key} must be integer [1, {cfg.max_position_embeddings}], "
                    f"got dtype={meta.storage.dtype_name}, shape={meta.size}"
                )
            continue
        if meta.storage.dtype_name not in ("float16", "bfloat16", "float32", "float64"):
            raise ValueError(
                f"RoCBert checkpoint tensor {key} is not floating point ({meta.storage.dtype_name})"
            )
        filtered_keys.append(key)

    key_set = set(filtered_keys)
    layer_indices = sorted({int(m.group(1)) for key in key_set if (m := _LAYER_RE.match(key))})
    if layer_indices != list(range(cfg.num_hidden_layers)):
        raise ValueError(
            f"RoCBert checkpoint encoder layers {layer_indices} disagree with "
            f"num_hidden_layers={cfg.num_hidden_layers}"
        )

    expected = _expected_shapes(cfg)
    missing = [key for key in expected if key not in key_set]
    if missing:
        raise KeyError(
            "RoCBert checkpoint is missing required tensors: "
            + ", ".join(missing[:8])
            + (" ..." if len(missing) > 8 else "")
        )

    optional_shapes = {
        "cls.predictions.bias": (cfg.vocab_size,),
        "cls.predictions.decoder.weight": (cfg.vocab_size, cfg.hidden_size),
        "cls.predictions.decoder.bias": (cfg.vocab_size,),
    }
    allowed = set(expected) | set(optional_shapes)
    unexpected = sorted(key_set - allowed)
    if unexpected:
        raise ValueError(
            "RoCBert checkpoint contains unexpected tensors: "
            + ", ".join(unexpected[:8])
            + (" ..." if len(unexpected) > 8 else "")
        )

    all_shapes = {**optional_shapes, **expected}
    logical_bytes = 0
    f32_materialized_bytes = 0
    for key in sorted(key_set):
        meta = meta_state[key]
        want_shape = all_shapes[key]
        if meta.size != want_shape:
            raise ValueError(f"RoCBert tensor {key} has shape {meta.size}, expected {want_shape}")
        elem_count = int(np.prod(want_shape, dtype=np.int64))
        logical_bytes += elem_count * meta.storage.itemsize
        f32_materialized_bytes += elem_count * 4

    for buf_key in _IGNORED_INT_BUFFERS:
        if buf_key in meta_state:
            buf_meta = meta_state[buf_key]
            logical_bytes += int(np.prod(buf_meta.size, dtype=np.int64)) * buf_meta.storage.itemsize

    if f32_materialized_bytes > _MAX_ARCHIVE_BYTES or logical_bytes > _MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"RoCBert checkpoint FP32 materialization ({f32_materialized_bytes} bytes) "
            f"exceeds {_MAX_ARCHIVE_BYTES}-byte host budget"
        )

    max_total_storage = min(_MAX_ARCHIVE_BYTES, max(16 * 1024 * 1024, logical_bytes * 2))
    seen_storages: dict[str, int] = {}
    seen_storage_specs: dict[str, tuple[str, int]] = {}
    for key, meta in meta_state.items():
        elem_count = int(np.prod(meta.size, dtype=np.int64))
        if meta.storage_offset != 0 or not _is_c_contiguous(meta.size, meta.stride):
            raise ValueError(
                f"RoCBert tensor {key} must have zero-offset C-contiguous layout in pytorch_model.bin"
            )
        if meta.storage.numel != elem_count:
            raise ValueError(
                f"RoCBert tensor {key} backing storage ({meta.storage.numel} elements) "
                f"disagrees with element count ({elem_count})"
            )
        spec = (meta.storage.dtype_name, meta.storage.numel)
        prev_spec = seen_storage_specs.get(meta.storage.key)
        if prev_spec is not None and prev_spec != spec:
            raise ValueError(
                f"RoCBert checkpoint has conflicting storage descriptor on data/{meta.storage.key}: "
                f"{prev_spec} vs {spec}"
            )
        seen_storage_specs[meta.storage.key] = spec
        blob_name = f"{prefix}data/{meta.storage.key}"
        blob_member = members.get(blob_name)
        if blob_member is None:
            raise ValueError(f"RoCBert checkpoint missing storage blob {blob_name}")
        want_nbytes = elem_count * meta.storage.itemsize
        if blob_member.size != want_nbytes:
            raise ValueError(
                f"RoCBert checkpoint storage {blob_name} has {blob_member.size} bytes, "
                f"expected {want_nbytes}"
            )
        seen_storages[meta.storage.key] = want_nbytes

    total_storage = sum(seen_storages.values())
    if total_storage > max_total_storage:
        raise ValueError(
            f"RoCBert checkpoint backing storage ({total_storage} bytes) exceeds allowed bound "
            f"({max_total_storage} bytes)"
        )
    # Verify local header + CRC-32 integrity on ignored integer buffer members as well.
    for buf_key in sorted(_IGNORED_INT_BUFFERS):
        if buf_key in meta_state:
            bmeta = meta_state[buf_key]
            bwant = bmeta.storage.numel * bmeta.storage.itemsize
            _ = _read_stored_member(handle, members[f"{prefix}data/{bmeta.storage.key}"], bwant)
    return prefix, {key: meta_state[key] for key in filtered_keys}


def _open_torch_checkpoint(model_dir: Path, cfg: RoCBertConfig) -> dict[str, np.ndarray]:
    """Validate and read stored-ZIP pytorch_model.bin without torch.load, zipfile, or Unpickler."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("RoCBert family requires torch in the build environment") from error

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    path = Path(model_dir) / "pytorch_model.bin"
    if not path.is_file():
        raise FileNotFoundError(f"Required RoCBert PyTorch checkpoint is missing: {path}")

    with path.open("rb") as handle:
        members = _read_stored_zip_index(handle)
        prefix, tensor_metas = _validate_archive_and_metadata(handle, members, cfg)
        storage_cache: dict[str, object] = {}
        weights: dict[str, np.ndarray] = {}
        for key, meta in tensor_metas.items():
            skey = meta.storage.key
            if skey not in storage_cache:
                want_nbytes = meta.storage.numel * meta.storage.itemsize
                member = members[f"{prefix}data/{skey}"]
                raw = bytearray(_read_stored_member(handle, member, want_nbytes))
                storage_cache[skey] = (
                    torch.frombuffer(raw, dtype=dtype_map[meta.storage.dtype_name])
                    if raw
                    else torch.empty(0, dtype=dtype_map[meta.storage.dtype_name])
                )
            flat = storage_cache[skey]
            view = torch.as_strided(flat, meta.size, meta.stride, meta.storage_offset)
            arr = np.ascontiguousarray(view.to(torch.float32).cpu().numpy(), dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError(f"RoCBert checkpoint tensor {key} contains non-finite values")
            weights[key] = arr
    return weights


def load_weights(model_dir: Path, cfg: RoCBertConfig) -> dict[str, np.ndarray]:
    """Validate checkpoint metadata and tied/untied MLM weights, returning float32 arrays."""
    weights = _open_torch_checkpoint(model_dir, cfg)

    word_table = weights["roc_bert.embeddings.word_embeddings.weight"]
    decoder_weight = weights.get("cls.predictions.decoder.weight")
    decoder_bias = weights.get("cls.predictions.decoder.bias")
    if cfg.tie_word_embeddings:
        if decoder_weight is not None and not np.array_equal(decoder_weight, word_table):
            raise ValueError(
                "RoCBert cls.predictions.decoder.weight differs from tied word_embeddings.weight"
            )
        if decoder_bias is not None and not np.array_equal(
            decoder_bias, weights["cls.predictions.bias"]
        ):
            raise ValueError(
                "RoCBert cls.predictions.decoder.bias differs from tied cls.predictions.bias"
            )
        weights["cls.predictions.decoder.weight"] = word_table
        weights["cls.predictions.decoder.bias"] = weights["cls.predictions.bias"]
    return weights
