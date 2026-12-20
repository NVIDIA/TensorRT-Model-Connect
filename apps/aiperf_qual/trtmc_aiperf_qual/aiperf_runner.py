# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invoke AIPerf and read its exports once they are finalized."""

from __future__ import annotations

import codecs
import errno
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import cancel, execution
from .config import Environment

READY_MARKER = ".aiperf_results_ready.json"
RAW_EXPORT = "profile_export_raw.jsonl"
_STREAM_LINE_THRESHOLD = 32768
_STREAM_CHUNK_BYTES = 262144
_STREAM_MAX_FIELD_BYTES = 524288


_NON_WS_RE = re.compile(rb"[^ \t\r\n]")
_STRUCT_WITH_COMMA_RE = re.compile(rb'["{}\[\],]')
_STRUCT_NO_COMMA_RE = re.compile(rb'["{}\[\]]')
_JSON_ESCAPABLE_ASCII_RE = re.compile(rb"[\x00-\x1f\x7f\\]")


def _skip_ws_in_chunk(buf: bytes, pos: int) -> int:
    m = _NON_WS_RE.search(buf, pos)
    return m.start() if m is not None else len(buf)


_CONTROL_REQUEST_KEYS = frozenset({
    "num_steps", "num_inference_steps", "num_sampling_steps",
    "guidance_scale", "cfg_scale", "min_guidance_scale", "max_guidance_scale",
    "num_frames", "video_num_frames", "height", "width", "media_type",
    "max_tokens", "max_new_tokens",
})
_RESPONSE_BODY_KEYS = frozenset({
    "trtmc_timing", "trtmc_observation", "usage", "request_id", "id", "choices",
})
_OBSERVATION_WORK_KEYS = frozenset({
    "output_tokens", "media_digest", "audio_digest",
})
_METADATA_SMALL_KEYS = frozenset({
    "benchmark_phase", "conversation_id", "session_num", "turn_index", "x_request_id", "was_cancelled",
})
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")


def _walk_matching(root: Path) -> dict[str, list[Path]]:
    """Recursively enumerate AIPerf export files under ``root`` using explicit ``os.scandir``
    so directory I/O errors (such as ``EIO`` or ``EACCES``) propagate instead of being swallowed
    by ``Path.glob()``. Follows symlinks to regular export files and ``raw_records`` directories
    with cycle detection; fails closed on dangling or non-regular symlinks at matching export names."""
    found: dict[str, list[Path]] = {"merged": [], "shards": [], "markers": [], "profiles": []}
    try:
        root_st = os.stat(root)
        top = os.scandir(root)
    except FileNotFoundError:
        return found
    visited_dirs: set[tuple[tuple[int, int], bool]] = {((root_st.st_dev, root_st.st_ino), root.name == "raw_records")}
    stack: list[tuple[Path, Any | None]] = [(root, top)]

    def _bucket_for(parent: Path, name: str) -> str | None:
        if name == RAW_EXPORT:
            return "merged"
        if parent.name == "raw_records" and name.endswith(".jsonl"):
            return "shards"
        if name == READY_MARKER:
            return "markers"
        if name == "profile_export.jsonl":
            return "profiles"
        return None

    while stack:
        cur, preopened = stack.pop()
        it = preopened if preopened is not None else os.scandir(cur)
        with it:
            for entry in it:
                name = entry.name
                bucket = _bucket_for(cur, name)
                if entry.is_symlink():
                    if bucket is not None:
                        target_st = os.stat(entry.path)
                        if not stat.S_ISREG(target_st.st_mode):
                            raise OSError(errno.EINVAL, f"non-regular symlink target for {entry.path}")
                        found[bucket].append(Path(entry.path))
                    elif name == "raw_records" or entry.is_dir(follow_symlinks=True):
                        target_st = os.stat(entry.path)
                        if stat.S_ISDIR(target_st.st_mode):
                            dir_state = ((target_st.st_dev, target_st.st_ino), name == "raw_records")
                            if dir_state not in visited_dirs:
                                visited_dirs.add(dir_state)
                                stack.append((Path(entry.path), None))
                elif entry.is_dir(follow_symlinks=False):
                    dir_st = entry.stat(follow_symlinks=False)
                    dir_state = ((dir_st.st_dev, dir_st.st_ino), name == "raw_records")
                    if dir_state not in visited_dirs:
                        visited_dirs.add(dir_state)
                        stack.append((Path(entry.path), None))
                elif entry.is_file(follow_symlinks=False) and bucket is not None:
                    found[bucket].append(Path(entry.path))
    for key in found:
        found[key].sort()
    return found


_JSON_STR_SCAN_RE = re.compile(rb'(?:[^"\\]+|\\[\s\S])*')


def _scan_json_string_end(buf: bytes, pos: int, escaped: bool) -> tuple[int, bool, bool]:
    """Advance through a JSON string body (starting AFTER the opening ``"``).
    Returns ``(new_pos, still_in_string, escaped)`` using SIMD ``bytes.find`` on plain text
    and a zero-backtracking C regex when dense ``\\\\\\"`` escapes are encountered."""
    n = len(buf)
    if escaped:
        if pos >= n:
            return n, True, True
        pos += 1
    if pos >= n:
        return n, True, False
    q = buf.find(b'"', pos)
    if q == -1:
        if buf[n - 1] != 92:
            return n, True, False
        bs = 0
        k = n - 1
        while k >= pos and buf[k] == 92:
            bs += 1
            k -= 1
        return n, True, (bs & 1) == 1
    if q == pos or buf[q - 1] != 92:
        return q + 1, False, False
    m = _JSON_STR_SCAN_RE.match(buf, pos)
    end = m.end() if m is not None else pos
    if end >= n:
        return n, True, False
    if buf[end] == 34:  # '"'
        return end + 1, False, False
    # Only remaining stop byte is a single trailing '\\' at buf[n - 1].
    return n, True, True


def _safe_json_string_split(seg: bytes) -> int:
    """Return the largest prefix length ``cut <= len(seg)`` that never splits a UTF-8 codepoint,
    a JSON escape sequence, or a UTF-16 surrogate pair ``\\uD800..``."""
    cut = len(seg)
    if cut == 0:
        return 0
    # 1. Back up past any incomplete trailing UTF-8 sequence.
    k = cut - 1
    cont = 0
    while k >= 0 and cont < 3 and (seg[k] & 0xC0) == 0x80:
        k -= 1
        cont += 1
    if k >= 0 and seg[k] >= 0xC0:
        lead = seg[k]
        need = 2 if lead < 0xE0 else (3 if lead < 0xF0 else 4)
        if cut - k < need:
            cut = k

    def _preceding_backslashes(idx: int) -> int:
        c = 0
        j = idx - 1
        while j >= 0 and seg[j] == 92:
            c += 1
            j -= 1
        return c

    # 2. Back up past an odd run of trailing backslashes (a dangling escape).
    if cut > 0 and (_preceding_backslashes(cut) & 1) == 1:
        cut -= 1
    # 3. Back up past an incomplete \uXXXX escape (\u, \uX, \uXX, \uXXX).
    for tail in (2, 3, 4, 5):
        if cut >= tail and seg[cut - tail:cut - tail + 2] == b"\\u" and (_preceding_backslashes(cut - tail) & 1) == 0:
            if all(b in _HEX_BYTES for b in seg[cut - tail + 2:cut]):
                cut -= tail
                break
    # 4. Back up past a trailing high surrogate \uD800..\uDBFF so surrogate pairs stay intact.
    if cut >= 6 and seg[cut - 6:cut - 4] == b"\\u" and (_preceding_backslashes(cut - 6) & 1) == 0:
        hex_part = seg[cut - 4:cut]
        if all(b in _HEX_BYTES for b in hex_part):
            code = int(hex_part, 16)
            if 0xD800 <= code <= 0xDBFF:
                cut -= 6
    return cut


def _stream_canonical_json_string(hasher: Any, handle: Any, inner_start: int, inner_end: int, *,
                                  deadline: float | None = None) -> tuple[bool, bool]:
    """Stream canonical ``json.dumps(s, ensure_ascii=True)[1:-1]`` for raw JSON string body
    ``[inner_start, inner_end)`` into ``hasher`` in 64 KiB chunks with deadline checks."""
    hasher.update(b'"')
    cur = inner_start
    handle.seek(cur)
    carry = b""
    chunk_sz = 65536
    while cur < inner_end or carry:
        if deadline is not None and time.monotonic() >= deadline:
            return False, True
        raw = handle.read(min(chunk_sz, inner_end - cur)) if cur < inner_end else b""
        cur += len(raw)
        at_end = cur >= inner_end
        seg = carry + raw
        if not seg:
            break
        if not at_end:
            cut = _safe_json_string_split(seg)
            if cut == 0:
                if len(seg) > 64:
                    return False, False
                carry = seg
                continue
            piece, carry = seg[:cut], seg[cut:]
        else:
            piece, carry = seg, b""
        if piece.isascii() and not _JSON_ESCAPABLE_ASCII_RE.search(piece):
            hasher.update(piece)
        else:
            try:
                decoded = json.loads(b'"' + piece + b'"')
            except ValueError:
                return False, False
            hasher.update(json.dumps(decoded, ensure_ascii=True)[1:-1].encode("ascii"))
    hasher.update(b'"')
    return True, False


def _iter_unescaped_json_string_chunks(handle: Any, str_start: int, str_end: int, *,
                                       deadline: float | None = None) -> Iterator[tuple[bytes | None, bool]]:
    """Yield ``(utf8_chunk, timed_out)`` for the unescaped contents of a JSON string span ``[str_start, str_end)``."""
    s, e, ws_to = _trim_span_ws_checked(handle, str_start, str_end, deadline=deadline)
    if ws_to:
        yield None, True
        return
    if e - s < 2:
        return
    handle.seek(s)
    if handle.read(1) != b'"':
        return
    handle.seek(e - 1)
    if handle.read(1) != b'"':
        return
    cur = s + 1
    inner_end = e - 1
    handle.seek(cur)
    carry = b""
    chunk_sz = 32768 if deadline is not None else 65536
    while cur < inner_end or carry:
        if deadline is not None and time.monotonic() >= deadline:
            yield None, True
            return
        if cur < inner_end:
            handle.seek(cur)
            raw = handle.read(min(chunk_sz, inner_end - cur))
        else:
            raw = b""
        cur += len(raw)
        at_end = cur >= inner_end
        seg = carry + raw
        if not seg:
            break
        if not at_end:
            cut = _safe_json_string_split(seg)
            if cut == 0:
                if len(seg) > 64:
                    return
                carry = seg
                continue
            piece, carry = seg[:cut], seg[cut:]
        else:
            piece, carry = seg, b""
        if b"\\" not in piece and piece.isascii():
            yield piece, False
        else:
            try:
                decoded = json.loads(b'"' + piece + b'"')
            except ValueError:
                return
            yield decoded.encode("utf-8", errors="replace"), False


def _decode_json_string_full(
    handle: Any,
    str_start: int,
    str_end: int,
    *,
    deadline: float | None = None,
) -> tuple[str | None, bool]:
    """Decode a full JSON string span ``[str_start, str_end)`` in bounded chunks with deadline checks."""
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    parts: list[str] = []
    saw_valid = False
    for piece, chunk_to in _iter_unescaped_json_string_chunks(handle, str_start, str_end, deadline=deadline):
        if chunk_to:
            return None, True
        saw_valid = True
        if piece:
            parts.append(dec.decode(piece, False))
    tail = dec.decode(b"", True)
    if tail:
        parts.append(tail)
    if not saw_valid:
        s, e, ws_to = _trim_span_ws_checked(handle, str_start, str_end, deadline=deadline)
        if ws_to:
            return None, True
        if e - s == 2:
            handle.seek(s)
            if handle.read(2) == b'""':
                return "", False
        return None, False
    return "".join(parts), False


def _stream_decode_or_hash_id(
    handle: Any,
    str_start: int,
    str_end: int,
    *,
    deadline: float | None = None,
) -> tuple[str | None, bool, bool]:
    """Decode a JSON string identifier ``[str_start, str_end)`` into its exact canonical sample ID
    matching ``execution.normalize_sample_id`` without materializing multi-megabyte strings.
    Returns ``(normalized_id_or_None, ok, timed_out)``."""
    threshold = execution._LONG_ID_HASH_THRESHOLD
    hasher = hashlib.sha256()
    parts: list[str] = []
    char_len = 0
    over_threshold = False
    s, e, ws_to = _trim_span_ws_checked(handle, str_start, str_end, deadline=deadline)
    if ws_to:
        return None, False, True
    if e - s < 2:
        return None, False, False
    handle.seek(s)
    if handle.read(1) != b'"':
        return None, False, False
    handle.seek(e - 1)
    if handle.read(1) != b'"':
        return None, False, False
    cur = s + 1
    inner_end = e - 1
    handle.seek(cur)
    carry = b""
    chunk_sz = 32768 if deadline is not None else 65536
    while cur < inner_end or carry:
        if deadline is not None and time.monotonic() >= deadline:
            return None, False, True
        raw = handle.read(min(chunk_sz, inner_end - cur)) if cur < inner_end else b""
        cur += len(raw)
        at_end = cur >= inner_end
        seg = carry + raw
        if not seg:
            break
        if not at_end:
            cut = _safe_json_string_split(seg)
            if cut == 0:
                if len(seg) > 64:
                    return None, False, False
                carry = seg
                continue
            piece, carry = seg[:cut], seg[cut:]
        else:
            piece, carry = seg, b""
        if b"\\" not in piece and piece.isascii():
            utf8_bytes = piece
            text = piece.decode("ascii")
        else:
            try:
                text = json.loads(b'"' + piece + b'"')
            except ValueError:
                return None, False, False
            utf8_bytes = text.encode("utf-8", errors="surrogatepass")
        hasher.update(utf8_bytes)
        if not over_threshold:
            char_len += len(text)
            if char_len > threshold:
                over_threshold = True
                parts.clear()
            else:
                parts.append(text)
    if deadline is not None and time.monotonic() >= deadline:
        return None, False, True
    if over_threshold:
        return execution.NormalizedSampleId(f"{execution._HASH_ID_PREFIX}{hasher.hexdigest()}"), True, False
    return execution.normalize_sample_id("".join(parts)), True, False


_WS_RUN_RE = re.compile(rb"[ \t\r\n]+")
_VALID_JSON_STR_RE = re.compile(rb'(?:[^"\\\x00-\x1f]+|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*')
_DIGITS_RE = re.compile(rb"[0-9]+")


def _append_compact_outside_string(buf: bytearray, seg: bytes, max_bytes: int) -> bool:
    """Append bytes guaranteed outside a JSON string into ``buf``, collapsing insignificant JSON
    whitespace runs to at most one space so legal whitespace padding never triggers overflow."""
    if not seg:
        return False
    compact = _WS_RUN_RE.sub(b" ", seg)
    if not buf and compact.startswith(b" "):
        compact = compact[1:]
    elif buf and buf[-1] == 32 and compact.startswith(b" "):
        compact = compact[1:]
    if not compact:
        return False
    if len(buf) + len(compact) > max_bytes:
        return True
    buf.extend(compact)
    return False


class _StreamingJsonValidator:
    """Streaming RFC 8259 JSON grammar validator using C-regex string/digit scans so multi-megabyte
    JSONL lines validate every interior token in O(N) time and O(depth) memory."""

    __slots__ = (
        "frames", "expect", "str_is_key", "str_esc", "num_state",
        "lit_target", "lit_pos", "bad", "saw_root", "_utf8_dec",
    )

    def __init__(self) -> None:
        self.frames: list[int] = []  # 1 = object, 2 = array
        self.expect: int = 0  # 0=VAL,1=OBJ_FIRST,2=OBJ_KEY,3=OBJ_COLON,4=ARR_FIRST,5=AFTER_VAL,6=STR,7=NUM,8=LIT
        self.str_is_key: bool = False
        self.str_esc: bytearray = bytearray()
        self.num_state: int = 0  # 0=SIGN,1=ZERO,2=INT,3=DOT,4=FRAC,5=E,6=ESIGN,7=EXP
        self.lit_target: bytes = b""
        self.lit_pos: int = 0
        self.bad: bool = False
        self.saw_root: bool = False
        self._utf8_dec = codecs.getincrementaldecoder("utf-8")("strict")

    def _finish_str_token(self) -> None:
        try:
            self._utf8_dec.decode(b"", final=True)
        except UnicodeDecodeError:
            self.bad = True
            return
        self._utf8_dec.reset()
        self.expect = 3 if self.str_is_key else 5

    def feed(self, buf: bytes) -> bool:
        if self.bad or not buf:
            return not self.bad
        n = len(buf)
        i = 0
        frames = self.frames
        while i < n and not self.bad:
            exp = self.expect
            if exp == 6:  # IN_STR
                if self.str_esc:
                    esc = self.str_esc
                    while i < n and esc:
                        b = buf[i]
                        if len(esc) == 1:
                            if b in (34, 92, 47, 98, 102, 110, 114, 116):
                                esc.clear()
                                i += 1
                                break
                            if b == 117:  # 'u'
                                esc.append(b)
                                i += 1
                            else:
                                self.bad = True
                                return False
                        else:
                            if b in _HEX_BYTES:
                                esc.append(b)
                                i += 1
                                if len(esc) == 6:
                                    esc.clear()
                                    break
                            else:
                                self.bad = True
                                return False
                    if esc or i >= n:
                        continue
                m = _VALID_JSON_STR_RE.match(buf, i)
                j = m.end() if m is not None else i
                if j > i:
                    piece = buf[i:j]
                    if not piece.isascii():
                        try:
                            self._utf8_dec.decode(piece, final=False)
                        except UnicodeDecodeError:
                            self.bad = True
                            return False
                    i = j
                if i >= n:
                    break
                ch = buf[i]
                if ch == 34:  # '"'
                    i += 1
                    self._finish_str_token()
                elif ch == 92:  # '\\'
                    rem = n - i
                    if rem == 1:
                        self.str_esc.append(92)
                        i = n
                    elif buf[i + 1] == 117 and rem < 6:
                        tail = buf[i:n]
                        if all(b in _HEX_BYTES for b in tail[2:]):
                            self.str_esc.extend(tail)
                            i = n
                        else:
                            self.bad = True
                            return False
                    else:
                        self.bad = True
                        return False
                else:
                    self.bad = True
                    return False
                continue
            if exp == 7:  # IN_NUM
                ch = buf[i]
                ns = self.num_state
                if 48 <= ch <= 57:
                    if ns == 0:
                        self.num_state = 1 if ch == 48 else 2
                        i += 1
                    elif ns == 1:
                        self.bad = True
                        return False
                    elif ns in (2, 4, 7):
                        m = _DIGITS_RE.match(buf, i)
                        i = m.end() if m is not None else i + 1
                    elif ns == 3:
                        self.num_state = 4
                        m = _DIGITS_RE.match(buf, i)
                        i = m.end() if m is not None else i + 1
                    elif ns in (5, 6):
                        self.num_state = 7
                        m = _DIGITS_RE.match(buf, i)
                        i = m.end() if m is not None else i + 1
                elif ch == 46 and ns in (1, 2):  # '.'
                    self.num_state = 3
                    i += 1
                elif ch in (101, 69) and ns in (1, 2, 4):  # 'e' / 'E'
                    self.num_state = 5
                    i += 1
                elif ch in (43, 45) and ns == 5:  # '+' / '-'
                    self.num_state = 6
                    i += 1
                elif ch in (32, 9, 10, 13, 44, 125, 93):
                    if ns in (1, 2, 4, 7):
                        self.expect = 5
                    else:
                        self.bad = True
                        return False
                else:
                    self.bad = True
                    return False
                continue
            if exp == 8:  # IN_LIT
                need = len(self.lit_target) - self.lit_pos
                avail = n - i
                take = need if avail >= need else avail
                if buf[i:i + take] != self.lit_target[self.lit_pos:self.lit_pos + take]:
                    self.bad = True
                    return False
                i += take
                self.lit_pos += take
                if self.lit_pos == len(self.lit_target):
                    self.expect = 5
                continue
            i = _skip_ws_in_chunk(buf, i)
            if i >= n:
                break
            ch = buf[i]
            if exp == 5:  # AFTER_VAL
                if not frames:
                    self.bad = True
                    return False
                top = frames[-1]
                if ch == 44:  # ','
                    self.expect = 2 if top == 1 else 0
                    i += 1
                elif ch == 125 and top == 1:  # '}'
                    frames.pop()
                    i += 1
                elif ch == 93 and top == 2:  # ']'
                    frames.pop()
                    i += 1
                else:
                    self.bad = True
                    return False
            elif exp == 3:  # OBJ_COLON
                if ch == 58:  # ':'
                    self.expect = 0
                    i += 1
                else:
                    self.bad = True
                    return False
            elif exp in (1, 2):  # OBJ_FIRST / OBJ_KEY
                if ch == 34:
                    self.str_is_key = True
                    self.str_esc.clear()
                    self._utf8_dec.reset()
                    self.expect = 6
                    i += 1
                elif ch == 125 and exp == 1:
                    frames.pop()
                    self.expect = 5
                    i += 1
                else:
                    self.bad = True
                    return False
            else:  # exp in (0, 4): VALUE or ARR_FIRST
                if exp == 4 and ch == 93:  # ']'
                    frames.pop()
                    self.expect = 5
                    i += 1
                    continue
                self.saw_root = True
                if ch == 123:  # '{'
                    frames.append(1)
                    self.expect = 1
                    i += 1
                elif ch == 91:  # '['
                    frames.append(2)
                    self.expect = 4
                    i += 1
                elif ch == 34:  # '"'
                    self.str_is_key = False
                    self.str_esc.clear()
                    self._utf8_dec.reset()
                    self.expect = 6
                    i += 1
                elif ch == 45:  # '-'
                    self.num_state = 0
                    self.expect = 7
                    i += 1
                elif ch == 48:  # '0'
                    self.num_state = 1
                    self.expect = 7
                    i += 1
                elif 49 <= ch <= 57:  # '1'..'9'
                    self.num_state = 2
                    self.expect = 7
                    i += 1
                elif ch == 116:  # 't'
                    self.lit_target = b"true"
                    self.lit_pos = 1
                    self.expect = 8
                    i += 1
                elif ch == 102:  # 'f'
                    self.lit_target = b"false"
                    self.lit_pos = 1
                    self.expect = 8
                    i += 1
                elif ch == 110:  # 'n'
                    self.lit_target = b"null"
                    self.lit_pos = 1
                    self.expect = 8
                    i += 1
                else:
                    self.bad = True
                    return False
        return not self.bad

    def finish(self) -> bool:
        if self.bad or not self.saw_root or self.frames:
            return False
        if self.expect == 5:
            return True
        if self.expect == 7 and self.num_state in (1, 2, 4, 7):
            return True
        return False


def _stream_extract_nested_object_from_chunks(
    chunks: Iterator[tuple[bytes | None, bool]],
    parent_key: str,
    want_fields: frozenset[str],
    *,
    max_field_bytes: int = 16 * 1024,
    deadline: float | None = None,
) -> tuple[dict[str, Any], set[str], bool]:
    """Stream-extract small ``want_fields`` from a depth-1 JSON object value keyed by ``parent_key``."""
    state = "START"
    depth = 0
    in_string = False
    escaped = False
    key_buf = bytearray()
    current_key = ""
    in_parent = False
    capturing = False
    val_buf = bytearray()
    val_overflow = False
    val_base_depth = 0
    captured: dict[str, bytes] = {}
    overflowed: set[str] = set()

    def _finish_val() -> None:
        nonlocal capturing, val_buf, val_overflow
        if capturing:
            if val_overflow:
                overflowed.add(current_key)
            else:
                captured[current_key] = bytes(val_buf).strip()
        capturing = False
        val_buf = bytearray()
        val_overflow = False

    steps = 0
    for segment, chunk_to in chunks:
        if chunk_to or (deadline is not None and time.monotonic() >= deadline):
            return {}, overflowed, True
        if not segment:
            continue
        seg_len = len(segment)
        pos = 0
        while pos < seg_len and state not in ("BAD", "DONE"):
            steps += 1
            if deadline is not None and (steps & 4095) == 0 and time.monotonic() >= deadline:
                return {}, overflowed, True
            if state == "START":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 123:
                    depth = 1
                    state = "EXPECT_KEY"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_KEY":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 125:
                    if in_parent and depth == 2:
                        state = "DONE"
                        break
                    depth -= 1
                    state = "DONE" if depth == 0 else "AFTER_VAL"
                    pos += 1
                elif ch == 34:
                    key_buf = bytearray()
                    escaped = False
                    state = "IN_KEY"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "IN_KEY":
                sk = pos
                pos, still_in, escaped = _scan_json_string_end(segment, pos, escaped)
                if len(key_buf) < 4096:
                    key_buf.extend(segment[sk:(pos - 1 if not still_in else pos)])
                if not still_in:
                    try:
                        current_key = json.loads(b'"' + bytes(key_buf) + b'"')
                    except ValueError:
                        current_key = key_buf.decode("utf-8", errors="replace")
                    state = "EXPECT_COLON"
            elif state == "EXPECT_COLON":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 58:
                    state = "EXPECT_VAL"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if not in_parent and depth == 1 and current_key == parent_key and ch == 123:
                    in_parent = True
                    depth = 2
                    state = "EXPECT_KEY"
                    pos += 1
                    continue
                capturing = in_parent and depth == 2 and current_key in want_fields
                val_buf = bytearray()
                val_overflow = False
                val_base_depth = depth
                in_string = False
                escaped = False
                state = "IN_VAL"
            elif state == "IN_VAL":
                if in_string:
                    ss = pos
                    pos, in_string, escaped = _scan_json_string_end(segment, pos, escaped)
                    if capturing and not val_overflow:
                        if len(val_buf) + (pos - ss) <= max_field_bytes:
                            val_buf.extend(segment[ss:pos])
                        else:
                            val_overflow = True
                    continue
                ch = segment[pos]
                if ch == 34:
                    in_string = True
                    escaped = False
                    if capturing and not val_overflow:
                        if len(val_buf) + 1 <= max_field_bytes:
                            val_buf.append(ch)
                        else:
                            val_overflow = True
                    pos += 1
                elif ch in (123, 91):
                    depth += 1
                    if capturing and not val_overflow:
                        if len(val_buf) + 1 <= max_field_bytes:
                            val_buf.append(ch)
                        else:
                            val_overflow = True
                    pos += 1
                elif ch in (125, 93):
                    if depth == val_base_depth:
                        _finish_val()
                        if ch == 125:
                            if in_parent and depth == 2:
                                state = "DONE"
                                break
                            depth -= 1
                            state = "DONE" if depth == 0 else "AFTER_VAL"
                            pos += 1
                        else:
                            state = "BAD"
                    else:
                        depth -= 1
                        if capturing and not val_overflow:
                            if len(val_buf) + 1 <= max_field_bytes:
                                val_buf.append(ch)
                            else:
                                val_overflow = True
                        pos += 1
                elif ch == 44 and depth == val_base_depth:
                    _finish_val()
                    state = "EXPECT_KEY"
                    pos += 1
                else:
                    if not capturing or val_overflow:
                        m = (_STRUCT_WITH_COMMA_RE if depth == val_base_depth else _STRUCT_NO_COMMA_RE).search(segment, pos + 1)
                        pos = m.start() if m is not None else seg_len
                    else:
                        if len(val_buf) + 1 <= max_field_bytes:
                            val_buf.append(ch)
                        else:
                            val_overflow = True
                        pos += 1
            elif state == "AFTER_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 44:
                    state = "EXPECT_KEY"
                    pos += 1
                elif ch == 125:
                    depth -= 1
                    state = "DONE" if depth == 0 else "AFTER_VAL"
                    pos += 1
                else:
                    state = "BAD"
        if state in ("BAD", "DONE"):
            break
    parsed: dict[str, Any] = {}
    for k, raw in captured.items():
        try:
            parsed[k] = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            overflowed.add(k)
    return parsed, overflowed, False


def _stream_extract_object_from_chunks(
    chunks: Iterator[tuple[bytes | None, bool]],
    want_fields: frozenset[str],
    *,
    max_field_bytes: int = _STREAM_MAX_FIELD_BYTES,
    deadline: float | None = None,
) -> tuple[dict[str, Any] | None, set[str], bool]:
    """Stream-extract top-level keys from a JSON object byte-chunk iterator.
    Returns ``(parsed_or_None, overflowed_keys, timed_out)``."""
    state = "START"
    depth = 0
    in_string = False
    escaped = False
    key_buf = bytearray()
    current_key = ""
    capturing = False
    val_buf = bytearray()
    val_overflow = False
    captured: dict[str, bytes] = {}
    overflowed: set[str] = set()
    saw_content = False

    def _finish() -> None:
        nonlocal capturing, val_buf, val_overflow
        if capturing:
            if val_overflow:
                overflowed.add(current_key)
            else:
                captured[current_key] = bytes(val_buf).strip()
        capturing = False
        val_buf = bytearray()
        val_overflow = False

    steps = 0
    for segment, chunk_to in chunks:
        if chunk_to or (deadline is not None and time.monotonic() >= deadline):
            return None, overflowed, True
        if not segment:
            continue
        seg_len = len(segment)
        pos = 0
        while pos < seg_len and state != "BAD":
            steps += 1
            if deadline is not None and (steps & 4095) == 0 and time.monotonic() >= deadline:
                return None, overflowed, True
            if state == "START":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 123:
                    saw_content = True
                    depth = 1
                    state = "EXPECT_KEY"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_KEY":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 125:
                    depth = 0
                    state = "AFTER_OBJ"
                    pos += 1
                elif ch == 34:
                    key_buf = bytearray()
                    escaped = False
                    state = "IN_KEY"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "IN_KEY":
                sk = pos
                pos, still_in, escaped = _scan_json_string_end(segment, pos, escaped)
                if len(key_buf) < 4096:
                    key_buf.extend(segment[sk:(pos - 1 if not still_in else pos)])
                if not still_in:
                    try:
                        current_key = json.loads(b'"' + bytes(key_buf) + b'"')
                    except ValueError:
                        current_key = key_buf.decode("utf-8", errors="replace")
                    state = "EXPECT_COLON"
            elif state == "EXPECT_COLON":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 58:
                    state = "EXPECT_VAL"
                    pos += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                capturing = current_key in want_fields
                val_buf = bytearray()
                val_overflow = False
                in_string = False
                escaped = False
                state = "IN_VAL"
            elif state == "IN_VAL":
                if in_string:
                    ss = pos
                    pos, in_string, escaped = _scan_json_string_end(segment, pos, escaped)
                    if capturing and not val_overflow:
                        if len(val_buf) + (pos - ss) <= max_field_bytes:
                            val_buf.extend(segment[ss:pos])
                        else:
                            val_overflow = True
                    continue
                ch = segment[pos]
                if ch == 34:
                    in_string = True
                    escaped = False
                    if capturing and not val_overflow:
                        if len(val_buf) + 1 <= max_field_bytes:
                            val_buf.append(ch)
                        else:
                            val_overflow = True
                    pos += 1
                elif ch in (123, 91):
                    depth += 1
                    if capturing and not val_overflow:
                        if len(val_buf) + 1 <= max_field_bytes:
                            val_buf.append(ch)
                        else:
                            val_overflow = True
                    pos += 1
                elif ch in (125, 93):
                    if depth == 1 and ch == 125:
                        _finish()
                        depth = 0
                        state = "AFTER_OBJ"
                        pos += 1
                    else:
                        depth -= 1
                        if depth < 1:
                            state = "BAD"
                            break
                        if capturing and not val_overflow:
                            if len(val_buf) + 1 <= max_field_bytes:
                                val_buf.append(ch)
                            else:
                                val_overflow = True
                        pos += 1
                elif ch == 44 and depth == 1:
                    _finish()
                    state = "EXPECT_KEY"
                    pos += 1
                else:
                    sp = pos
                    m = (_STRUCT_WITH_COMMA_RE if depth == 1 else _STRUCT_NO_COMMA_RE).search(segment, pos + 1)
                    pos = m.start() if m is not None else seg_len
                    if capturing and not val_overflow:
                        if _append_compact_outside_string(val_buf, segment[sp:pos], max_field_bytes):
                            val_overflow = True
            elif state == "AFTER_OBJ":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos < seg_len:
                    state = "BAD"
    if not saw_content or state != "AFTER_OBJ" or depth != 0:
        return None, overflowed, False
    parsed: dict[str, Any] = {}
    for key, raw_val in captured.items():
        try:
            parsed[key] = json.loads(raw_val.decode("utf-8", errors="replace"))
        except ValueError:
            overflowed.add(key)
    return parsed, overflowed, False


def _read_bounded_json_string_preview(handle: Any, start: int, end: int, *, max_bytes: int = 4096,
                                      deadline: float | None = None) -> tuple[str, bool]:
    s, e, ws_to = _trim_span_ws_checked(handle, start, end, deadline=deadline)
    if ws_to:
        return "", True
    if e - s <= max_bytes:
        handle.seek(s)
        raw = handle.read(e - s)
        try:
            val = json.loads(raw.decode("utf-8", errors="replace"))
            return (val if isinstance(val, str) else str(val)), False
        except ValueError:
            return raw.decode("utf-8", errors="replace")[:max_bytes], False
    handle.seek(s)
    first_b = handle.read(1)
    if first_b == b'"':
        out = bytearray()
        for piece, chunk_to in _iter_unescaped_json_string_chunks(handle, s, e, deadline=deadline):
            if chunk_to:
                return "", True
            if piece:
                need = max_bytes - len(out)
                if need > 0:
                    out.extend(piece[:need])
                if len(out) >= max_bytes:
                    break
        return out.decode("utf-8", errors="replace"), False
    handle.seek(s)
    head = handle.read(min(max_bytes, e - s))
    return head.decode("utf-8", errors="replace")[:max_bytes], False


@dataclass
class _EmbeddedErrorCursor:
    inner_start: int
    inner_end: int
    cur: int
    trim_done: bool = True
    trim_s: int = 0
    trim_e: int = 0
    trim_left_done: bool = False
    carry: bytes = b""
    started: bool = False
    is_json_obj: bool = False
    plain_head: bytearray = None  # type: ignore[assignment]
    first_chunk: bytes = b""
    state: str = "START"
    depth: int = 0
    val_base_depth: int = 0
    in_string: bool = False
    escaped: bool = False
    key_buf: bytearray = None  # type: ignore[assignment]
    outer_key: str = ""
    inner_key: str = ""
    in_error_obj: bool = False
    capture_kind: str = ""
    code_buf: bytearray = None  # type: ignore[assignment]
    msg_head: bytearray = None  # type: ignore[assignment]
    msg_escape_carry: bytes = b""
    cap_tail: str = ""
    cap_tail_prev_word: bool = False
    cap_seen_verb: bool = False
    cap_verb_snippet: str | None = None
    capacity_snippet: str | None = None
    inner_code: str | None = None
    found_inner_error: bool = False
    pending_segment: bytes = b""
    pending_pos: int = 0

    def __post_init__(self) -> None:
        if self.plain_head is None:
            self.plain_head = bytearray()
        if self.key_buf is None:
            self.key_buf = bytearray()
        if self.code_buf is None:
            self.code_buf = bytearray()
        if self.msg_head is None:
            self.msg_head = bytearray()


def _extract_embedded_json_error_resumable(
    handle: Any,
    start: int,
    end: int,
    *,
    deadline: float | None = None,
    cursor: _EmbeddedErrorCursor | None = None,
) -> tuple[str | None, bool, _EmbeddedErrorCursor | None]:
    """Resumably stream-parse a huge JSON-encoded string ``error.message`` (such as a 611 KB HTTP 422
    response body) to preserve inner ``{"error": {"code": ..., "message": ...}}`` structure and exact
    streaming capacity-limit detection (matching HEAD's single-line semantics across arbitrary chunk
    boundaries without quadratic regex backtracking)."""
    from .absolute import CAPACITY_NOUN_RE, CAPACITY_VERB_RE

    if cursor is None:
        c = _EmbeddedErrorCursor(
            inner_start=0, inner_end=0, cur=0,
            trim_done=False, trim_s=start, trim_e=end, trim_left_done=False,
        )
    else:
        c = cursor

    if not c.trim_done:
        s, e, left_done, ws_to = _trim_span_ws_step(
            handle, c.trim_s, c.trim_e, left_done=c.trim_left_done, deadline=deadline,
        )
        c.trim_s, c.trim_e, c.trim_left_done = s, e, left_done
        if ws_to:
            return None, True, c
        c.trim_done = True
        if e - s <= 4096:
            val, to = _read_bounded_json_string_preview(handle, s, e, max_bytes=4096, deadline=deadline)
            return val, to, (c if to else None)
        handle.seek(s)
        if handle.read(1) != b'"':
            val, to = _read_bounded_json_string_preview(handle, s, e, max_bytes=4096, deadline=deadline)
            return val, to, (c if to else None)
        handle.seek(e - 1)
        if handle.read(1) != b'"':
            val, to = _read_bounded_json_string_preview(handle, s, e, max_bytes=4096, deadline=deadline)
            return val, to, (c if to else None)
        c.inner_start = s + 1
        c.inner_end = e - 1
        c.cur = s + 1

    def _feed_capacity_line_part(part: str, *, line_end: bool = False) -> None:
        if c.capacity_snippet is not None or (not part and not line_end):
            return
        sentinel = "a" if c.cap_tail_prev_word else " "
        window = sentinel + c.cap_tail + part
        if not c.cap_seen_verb:
            mv = CAPACITY_VERB_RE.search(window, 1)
            if mv is not None and (mv.end() < len(window) or line_end):
                c.cap_seen_verb = True
                v_lo = max(1, mv.start() - 32)
                v_hi = min(len(window), mv.end() + 48)
                c.cap_verb_snippet = window[v_lo:v_hi]
                mn = CAPACITY_NOUN_RE.search(window, mv.end())
                if mn is not None:
                    n_lo = max(mv.end(), mn.start() - 32)
                    n_hi = min(len(window), mn.end() + 32)
                    c.capacity_snippet = f"{c.cap_verb_snippet} {window[n_lo:n_hi]}"
                # Discard everything up to mv.end() so nouns before the verb can never re-enter cap_tail.
                post = window[mv.end():]
                if len(post) > 64:
                    prev_ch = post[-65]
                    c.cap_tail_prev_word = prev_ch.isalnum() or prev_ch == "_"
                    c.cap_tail = post[-64:]
                else:
                    prev_ch = window[mv.end() - 1]
                    c.cap_tail_prev_word = prev_ch.isalnum() or prev_ch == "_"
                    c.cap_tail = post
                return
            combined = c.cap_tail + part
            if len(combined) > 64:
                prev_ch = combined[-65]
                c.cap_tail_prev_word = prev_ch.isalnum() or prev_ch == "_"
                c.cap_tail = combined[-64:]
            else:
                c.cap_tail = combined
        else:
            mn = CAPACITY_NOUN_RE.search(window, 1)
            if mn is not None:
                n_lo = max(1, mn.start() - 32)
                n_hi = min(len(window), mn.end() + 32)
                c.capacity_snippet = f"{c.cap_verb_snippet} {window[n_lo:n_hi]}"
            combined = c.cap_tail + part
            if len(combined) > 64:
                prev_ch = combined[-65]
                c.cap_tail_prev_word = prev_ch.isalnum() or prev_ch == "_"
                c.cap_tail = combined[-64:]
            else:
                c.cap_tail = combined

    def _feed_capacity_text(text: str, *, final: bool = False) -> None:
        if c.capacity_snippet is not None:
            return
        if "\n" not in text:
            _feed_capacity_line_part(text, line_end=final)
            if final:
                c.cap_tail = ""
                c.cap_tail_prev_word = False
                c.cap_seen_verb = False
                c.cap_verb_snippet = None
            return
        lines = text.split("\n")
        for idx, seg in enumerate(lines):
            is_last = idx == len(lines) - 1
            _feed_capacity_line_part(seg, line_end=(not is_last or final))
            if not is_last or final:
                c.cap_tail = ""
                c.cap_tail_prev_word = False
                c.cap_seen_verb = False
                c.cap_verb_snippet = None
            if c.capacity_snippet is not None:
                return

    def _consume_msg_raw(raw_bytes: bytes) -> None:
        if not raw_bytes:
            return
        seg = c.msg_escape_carry + raw_bytes
        cut = _safe_json_string_split(seg)
        if cut == 0:
            if len(seg) <= 64:
                c.msg_escape_carry = seg
            else:
                c.msg_escape_carry = b""
            return
        piece, c.msg_escape_carry = seg[:cut], seg[cut:]
        try:
            decoded = json.loads(b'"' + piece + b'"') if b"\\" in piece else piece.decode("utf-8", errors="replace")
        except ValueError:
            decoded = piece.decode("utf-8", errors="replace")
        dec_bytes = decoded.encode("utf-8", errors="replace")
        if len(c.msg_head) < 2048:
            c.msg_head.extend(dec_bytes[:2048 - len(c.msg_head)])
        _feed_capacity_text(decoded)

    def _flush_msg_carry() -> None:
        if c.msg_escape_carry:
            piece, c.msg_escape_carry = c.msg_escape_carry, b""
            try:
                decoded = json.loads(b'"' + piece + b'"')
            except ValueError:
                decoded = piece.decode("utf-8", errors="replace")
            dec_bytes = decoded.encode("utf-8", errors="replace")
            if len(c.msg_head) < 2048:
                c.msg_head.extend(dec_bytes[:2048 - len(c.msg_head)])
            _feed_capacity_text(decoded, final=True)
        else:
            _feed_capacity_text("", final=True)

    chunk_sz = 32768 if deadline is not None else 65536
    handle.seek(c.cur)
    steps = 0
    while c.pending_pos < len(c.pending_segment) or c.cur < c.inner_end or c.carry:
        if deadline is not None and time.monotonic() >= deadline:
            return None, True, c
        if c.pending_pos < len(c.pending_segment):
            segment = c.pending_segment
            pos = c.pending_pos
        else:
            raw = handle.read(min(chunk_sz, c.inner_end - c.cur)) if c.cur < c.inner_end else b""
            c.cur += len(raw)
            at_end = c.cur >= c.inner_end
            seg = c.carry + raw
            if not seg:
                break
            if not at_end:
                cut = _safe_json_string_split(seg)
                if cut == 0:
                    if len(seg) > 64:
                        break
                    c.carry = seg
                    continue
                piece, c.carry = seg[:cut], seg[cut:]
            else:
                piece, c.carry = seg, b""
            if b"\\" not in piece and piece.isascii():
                segment = piece
            else:
                try:
                    decoded = json.loads(b'"' + piece + b'"')
                except ValueError:
                    break
                segment = decoded.encode("utf-8", errors="replace")
            if not segment:
                continue
            if not c.started:
                c.started = True
                c.first_chunk = segment[:4096]
                trimmed_first = segment.lstrip()
                c.is_json_obj = trimmed_first.startswith(b"{")
                if not c.is_json_obj:
                    c.plain_head.extend(segment[:4096])
                    if len(c.plain_head) >= 4096:
                        return c.plain_head.decode("utf-8", errors="replace"), False, None
                    continue
            elif not c.is_json_obj:
                if len(c.plain_head) < 4096:
                    c.plain_head.extend(segment[:4096 - len(c.plain_head)])
                if len(c.plain_head) >= 4096:
                    return c.plain_head.decode("utf-8", errors="replace"), False, None
                continue
            c.pending_segment = segment
            c.pending_pos = 0
            pos = 0

        seg_len = len(segment)
        while pos < seg_len and c.state != "BAD":
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                c.pending_segment = segment
                c.pending_pos = pos
                return None, True, c
            if c.state == "START":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 123:
                    c.depth = 1
                    c.state = "EXPECT_KEY"
                    pos += 1
                else:
                    c.state = "BAD"
            elif c.state == "EXPECT_KEY":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 125:
                    if c.depth == 2 and c.in_error_obj:
                        c.in_error_obj = False
                    c.depth -= 1
                    c.state = "AFTER_OBJ" if c.depth == 0 else "AFTER_VAL"
                    pos += 1
                elif ch == 34:
                    c.key_buf = bytearray()
                    c.escaped = False
                    c.state = "IN_KEY"
                    pos += 1
                else:
                    c.state = "BAD"
            elif c.state == "IN_KEY":
                sk = pos
                pos, still_in, c.escaped = _scan_json_string_end(segment, pos, c.escaped)
                if len(c.key_buf) < 4096:
                    c.key_buf.extend(segment[sk:(pos - 1 if not still_in else pos)])
                if not still_in:
                    try:
                        k_name = json.loads(b'"' + bytes(c.key_buf) + b'"')
                    except ValueError:
                        k_name = c.key_buf.decode("utf-8", errors="replace")
                    if c.depth == 1:
                        c.outer_key = k_name
                    elif c.depth == 2 and c.in_error_obj:
                        c.inner_key = k_name
                    c.state = "EXPECT_COLON"
            elif c.state == "EXPECT_COLON":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 58:
                    c.state = "EXPECT_VAL"
                    pos += 1
                else:
                    c.state = "BAD"
            elif c.state == "EXPECT_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if c.depth == 1 and c.outer_key == "error" and ch == 123:
                    c.in_error_obj = True
                    c.found_inner_error = True
                    c.depth = 2
                    c.state = "EXPECT_KEY"
                    pos += 1
                elif c.depth == 2 and c.in_error_obj and c.inner_key == "code" and ch == 34:
                    c.capture_kind = "code"
                    c.code_buf = bytearray()
                    c.in_string = True
                    c.escaped = False
                    c.state = "IN_CAPTURED_STR"
                    pos += 1
                elif c.depth == 2 and c.in_error_obj and c.inner_key == "message" and ch == 34:
                    c.capture_kind = "message"
                    c.in_string = True
                    c.escaped = False
                    c.state = "IN_CAPTURED_STR"
                    pos += 1
                else:
                    c.in_string = False
                    c.escaped = False
                    c.val_base_depth = c.depth
                    c.state = "SKIP_VAL"
            elif c.state == "IN_CAPTURED_STR":
                ss = pos
                pos, c.in_string, c.escaped = _scan_json_string_end(segment, pos, c.escaped)
                raw_part = segment[ss:(pos - 1 if not c.in_string else pos)]
                if c.capture_kind == "code":
                    if len(c.code_buf) < 512:
                        c.code_buf.extend(raw_part[:512 - len(c.code_buf)])
                elif c.capture_kind == "message":
                    _consume_msg_raw(raw_part)
                if not c.in_string:
                    if c.capture_kind == "code":
                        try:
                            c.inner_code = json.loads(b'"' + bytes(c.code_buf) + b'"')
                        except ValueError:
                            c.inner_code = c.code_buf.decode("utf-8", errors="replace")
                    elif c.capture_kind == "message":
                        _flush_msg_carry()
                    c.capture_kind = ""
                    c.state = "AFTER_VAL"
            elif c.state == "SKIP_VAL":
                if c.in_string:
                    pos, c.in_string, c.escaped = _scan_json_string_end(segment, pos, c.escaped)
                    continue
                ch = segment[pos]
                if ch == 34:
                    c.in_string = True
                    c.escaped = False
                    pos += 1
                elif ch in (123, 91):
                    c.depth += 1
                    pos += 1
                elif ch in (125, 93):
                    if c.depth == c.val_base_depth:
                        if ch == 125:
                            if c.depth == 2 and c.in_error_obj:
                                c.in_error_obj = False
                            c.depth -= 1
                            c.state = "AFTER_OBJ" if c.depth == 0 else "AFTER_VAL"
                            pos += 1
                        else:
                            c.state = "BAD"
                    else:
                        c.depth -= 1
                        pos += 1
                elif ch == 44 and c.depth == c.val_base_depth:
                    c.state = "EXPECT_KEY"
                    pos += 1
                else:
                    m = (_STRUCT_WITH_COMMA_RE if c.depth == c.val_base_depth else _STRUCT_NO_COMMA_RE).search(segment, pos + 1)
                    pos = m.start() if m is not None else seg_len
            elif c.state == "AFTER_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 44:
                    c.state = "EXPECT_KEY"
                    pos += 1
                elif ch == 125:
                    if c.depth == 2 and c.in_error_obj:
                        c.in_error_obj = False
                    c.depth -= 1
                    c.state = "AFTER_OBJ" if c.depth == 0 else "AFTER_VAL"
                    pos += 1
                else:
                    c.state = "BAD"
            elif c.state == "AFTER_OBJ":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos < seg_len:
                    c.state = "BAD"
        c.pending_segment = b""
        c.pending_pos = 0
        if c.state == "BAD":
            break

    if not c.started:
        return "", False, None
    if not c.is_json_obj:
        return c.plain_head.decode("utf-8", errors="replace"), False, None
    if c.found_inner_error:
        inner_obj: dict[str, Any] = {}
        if c.inner_code is not None:
            inner_obj["code"] = c.inner_code
        inner_msg = c.capacity_snippet if c.capacity_snippet is not None else c.msg_head.decode("utf-8", errors="replace")
        inner_obj["message"] = inner_msg
        return json.dumps({"error": inner_obj}), False, None
    return c.first_chunk[:4096].decode("utf-8", errors="replace"), False, None


def _extract_embedded_json_error(
    handle: Any,
    start: int,
    end: int,
    *,
    deadline: float | None = None,
) -> tuple[str | None, bool]:
    val, timed_out, _ = _extract_embedded_json_error_resumable(handle, start, end, deadline=deadline)
    return val, timed_out


def _resolve_overflow_fields(
    handle: Any,
    parsed: dict[str, Any],
    field_spans: Mapping[str, tuple[int, int]],
    overflowed: set[str],
    *,
    deadline: float | None = None,
    done: set[str] | None = None,
    unverified_acc: set[str] | None = None,
    sub_state: dict[str, Any] | None = None,
) -> tuple[set[str], bool]:
    """Stream-extract small essential sub-fields from any wanted field that exceeded ``_STREAM_MAX_FIELD_BYTES``.
    Progress is checkpointed into ``done`` / ``unverified_acc`` / ``sub_state`` when supplied so tight poll
    slices make strict monotonic progress without rescanning completed fields.
    Returns ``(still_unverified_keys, timed_out)``."""
    resolved = done if done is not None else set()
    unverified = unverified_acc if unverified_acc is not None else set()
    state = sub_state if sub_state is not None else {}
    for key in sorted(overflowed):
        if key in resolved:
            continue
        if deadline is not None and time.monotonic() >= deadline:
            return unverified | (overflowed - resolved), True
        span = field_spans.get(key)
        if span is None:
            unverified.add(key)
            resolved.add(key)
            continue
        fs, fe, ws_to = _trim_span_ws_resumable(
            handle, span[0], span[1], deadline=deadline, state=state, state_key=f"trim:{key}",
        )
        if ws_to:
            return unverified | (overflowed - resolved), True
        if key == "error":
            handle.seek(fs)
            first_b = handle.read(1)
            if first_b == b"{":
                sub_spans = state.get("error_sub_spans")
                if sub_spans is None and "error_sub_spans" not in state:
                    scan_cur = state.get("error_scan")
                    sub_spans, sub_to, scan_cur = _scan_object_key_spans_resumable(
                        handle, fs, fe, deadline=deadline, cursor=scan_cur,
                    )
                    if sub_to:
                        state["error_scan"] = scan_cur
                        return unverified | (overflowed - resolved), True
                    state.pop("error_scan", None)
                    state["error_sub_spans"] = sub_spans
                if sub_spans is not None:
                    err_obj: dict[str, Any] = state.setdefault("error_obj", {})
                    if not state.get("error_meta_done"):
                        for sub_k in ("type", "code"):
                            if sub_k in sub_spans and sub_k not in err_obj:
                                ss, se = sub_spans[sub_k]
                                ss_t, se_t, sub_ws_to = _trim_span_ws_resumable(
                                    handle, ss, se, deadline=deadline, state=state, state_key=f"err_trim:{sub_k}",
                                )
                                if sub_ws_to:
                                    return unverified | (overflowed - resolved), True
                                if se_t - ss_t <= 4096:
                                    handle.seek(ss_t)
                                    try:
                                        err_obj[sub_k] = json.loads(handle.read(se_t - ss_t).decode("utf-8", errors="replace"))
                                    except ValueError:
                                        pass
                        state["error_meta_done"] = True
                    if "message" in sub_spans:
                        ms, me = sub_spans["message"]
                        msg_val, msg_to, msg_cur = _extract_embedded_json_error_resumable(
                            handle, ms, me, deadline=deadline, cursor=state.get("error_msg_cursor"),
                        )
                        if msg_to:
                            state["error_msg_cursor"] = msg_cur
                            return unverified | (overflowed - resolved), True
                        state.pop("error_msg_cursor", None)
                        if msg_val is not None:
                            err_obj["message"] = msg_val
                    if not err_obj:
                        err_obj = {"type": "_OverflowError", "message": "<overflowed error object>"}
                        unverified.add("error")
                    parsed["error"] = err_obj
                    for tmp_k in ("error_sub_spans", "error_obj", "error_meta_done", "error_msg_cursor",
                                  "trim:error", "err_trim:type", "err_trim:code"):
                        state.pop(tmp_k, None)
                    resolved.add("error")
                    continue
                state.pop("error_sub_spans", None)
            preview, prev_to = _read_bounded_json_string_preview(handle, fs, fe, max_bytes=1024, deadline=deadline)
            if prev_to:
                return unverified | (overflowed - resolved), True
            parsed["error"] = {"type": "_OverflowError", "message": preview}
            unverified.add("error")
            state.pop("trim:error", None)
            resolved.add("error")
        elif key == "metadata":
            sub_spans = state.get("metadata_sub_spans")
            if sub_spans is None and "metadata_sub_spans" not in state:
                scan_cur = state.get("metadata_scan")
                sub_spans, sub_to, scan_cur = _scan_object_key_spans_resumable(
                    handle, fs, fe, deadline=deadline, cursor=scan_cur,
                )
                if sub_to:
                    state["metadata_scan"] = scan_cur
                    return unverified | (overflowed - resolved), True
                state.pop("metadata_scan", None)
                state["metadata_sub_spans"] = sub_spans
            if sub_spans is None:
                state.pop("metadata_sub_spans", None)
                state.pop("trim:metadata", None)
                unverified.add("metadata")
                resolved.add("metadata")
                continue
            meta_obj: dict[str, Any] = state.setdefault("metadata_obj", {})
            meta_bad = bool(state.get("metadata_bad", False))
            for sub_k in sorted(_METADATA_SMALL_KEYS):
                if sub_k in meta_obj or sub_k not in sub_spans:
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    state["metadata_bad"] = meta_bad
                    return unverified | (overflowed - resolved), True
                ss, se = sub_spans[sub_k]
                ss_t, se_t, sub_ws_to = _trim_span_ws_resumable(
                    handle, ss, se, deadline=deadline, state=state, state_key=f"meta_trim:{sub_k}",
                )
                if sub_ws_to:
                    state["metadata_bad"] = meta_bad
                    return unverified | (overflowed - resolved), True
                if se_t - ss_t <= 16384:
                    handle.seek(ss_t)
                    try:
                        val = json.loads(handle.read(se_t - ss_t).decode("utf-8", errors="replace"))
                        meta_obj[sub_k] = execution.normalize_sample_id(val) if sub_k in ("conversation_id", "x_request_id") else val
                    except ValueError:
                        meta_bad = True
                elif sub_k in ("conversation_id", "x_request_id"):
                    norm_id, id_ok, id_to = _stream_decode_or_hash_id(handle, ss_t, se_t, deadline=deadline)
                    if id_to:
                        state["metadata_bad"] = meta_bad
                        return unverified | (overflowed - resolved), True
                    if id_ok and norm_id is not None:
                        meta_obj[sub_k] = norm_id
                    else:
                        meta_bad = True
                else:
                    # Non-ID required metadata scalar (e.g. was_cancelled, benchmark_phase) still exceeded
                    # limit after trimming whitespace: fail closed instead of dropping the field.
                    meta_bad = True
            if meta_bad:
                unverified.add("metadata")
            parsed["metadata"] = meta_obj
            state.pop("metadata_sub_spans", None)
            state.pop("metadata_obj", None)
            state.pop("metadata_bad", None)
            state.pop("trim:metadata", None)
            resolved.add("metadata")
        elif key == "responses":
            item_spans = state.get("responses_items")
            if item_spans is None:
                item_spans, items_to = _scan_array_item_spans(handle, fs, fe, deadline=deadline)
                if items_to:
                    return unverified | (overflowed - resolved), True
                if item_spans is None:
                    unverified.add("responses")
                    resolved.add("responses")
                    continue
                state["responses_items"] = item_spans
                state["responses_idx"] = 0
                state["responses_out"] = []
                state["responses_ok"] = True
            reconstructed: list[dict[str, Any]] = state["responses_out"]
            resp_ok: bool = state["responses_ok"]
            idx = int(state["responses_idx"])
            while idx < len(item_spans):
                if deadline is not None and time.monotonic() >= deadline:
                    state["responses_idx"] = idx
                    state["responses_ok"] = resp_ok
                    return unverified | (overflowed - resolved), True
                is_, ie_ = item_spans[idx]
                is_, ie_, i_ws_to = _trim_span_ws_checked(handle, is_, ie_, deadline=deadline)
                if i_ws_to:
                    state["responses_idx"] = idx
                    state["responses_ok"] = resp_ok
                    return unverified | (overflowed - resolved), True
                if ie_ - is_ <= _STREAM_MAX_FIELD_BYTES:
                    handle.seek(is_)
                    try:
                        item = json.loads(handle.read(ie_ - is_).decode("utf-8", errors="replace"))
                        if isinstance(item, dict):
                            reconstructed.append(item)
                    except ValueError:
                        resp_ok = False
                    idx += 1
                    continue
                scan_cur = state.get("responses_item_scan")
                sub_spans, sub_to, scan_cur = _scan_object_key_spans_resumable(
                    handle, is_, ie_, deadline=deadline, cursor=scan_cur,
                )
                if sub_to:
                    state["responses_item_scan"] = scan_cur
                    state["responses_idx"] = idx
                    state["responses_ok"] = resp_ok
                    return unverified | (overflowed - resolved), True
                state.pop("responses_item_scan", None)
                if sub_spans is None or "text" not in sub_spans:
                    resp_ok = False
                    idx += 1
                    continue
                ts, te = sub_spans["text"]
                body, body_ov, body_to = _stream_extract_object_from_chunks(
                    _iter_unescaped_json_string_chunks(handle, ts, te, deadline=deadline),
                    _RESPONSE_BODY_KEYS, deadline=deadline,
                )
                if body_to:
                    state["responses_idx"] = idx
                    state["responses_ok"] = resp_ok
                    return unverified | (overflowed - resolved), True
                if body is None:
                    resp_ok = False
                    idx += 1
                    continue
                if "trtmc_timing" in body_ov or "request_id" in body_ov or "id" in body_ov:
                    resp_ok = False
                # Large valid observations (e.g. segmentation masks, depth maps, feature tensors) may exceed the
                # streaming cap without invalidating HTTP 200 timing; extract small work-signature fields separately
                # and mark truncation so variable-work checks fail closed without turning valid timings into errors.
                if "trtmc_observation" in body_ov:
                    obs_work, _obs_ov, obs_to = _stream_extract_nested_object_from_chunks(
                        _iter_unescaped_json_string_chunks(handle, ts, te, deadline=deadline),
                        "trtmc_observation",
                        _OBSERVATION_WORK_KEYS,
                        deadline=deadline,
                    )
                    if obs_to:
                        state["responses_idx"] = idx
                        state["responses_ok"] = resp_ok
                        return unverified | (overflowed - resolved), True
                    body["_observation_truncated"] = True
                    if obs_work:
                        body["trtmc_observation"] = obs_work
                elif "choices" in body_ov and "trtmc_observation" not in body:
                    body["_observation_truncated"] = True
                reconstructed.append({"text": json.dumps(body)})
                idx += 1
            for k in ("responses_items", "responses_idx", "responses_out", "responses_ok", "responses_item_scan"):
                state.pop(k, None)
            parsed["responses"] = reconstructed
            if not resp_ok:
                unverified.add("responses")
            resolved.add("responses")
        else:
            unverified.add(key)
            resolved.add(key)
    return unverified, False


@dataclass
class _StreamLineCursor:
    """Resumable intra-line parser state for streaming multi-megabyte JSONL records across poll slices."""
    line_start: int
    file_pos: int
    state: str = "START"
    depth: int = 0
    in_string: bool = False
    escaped: bool = False
    key_buf: bytearray = None  # type: ignore[assignment]
    current_key: str = ""
    capturing: bool = False
    val_buf: bytearray = None  # type: ignore[assignment]
    val_start: int | None = None
    val_overflow: bool = False
    captured: dict[str, bytes] = None  # type: ignore[assignment]
    field_spans: dict[str, tuple[int, int]] = None  # type: ignore[assignment]
    overflowed: set[str] = None  # type: ignore[assignment]
    payload_start: int | None = None
    payload_span: tuple[int, int] | None = None
    saw_content: bool = False
    hasher: Any = None
    prefix_hasher: Any = None
    line_complete: bool = False
    saw_newline: bool = False
    parsed_base: dict[str, Any] | None = None
    overflow_done: set[str] = None  # type: ignore[assignment]
    overflow_unverified: set[str] = None  # type: ignore[assignment]
    overflow_sub_state: dict[str, Any] = None  # type: ignore[assignment]
    json_validator: _StreamingJsonValidator | None = None

    def __post_init__(self) -> None:
        if self.key_buf is None:
            self.key_buf = bytearray()
        if self.val_buf is None:
            self.val_buf = bytearray()
        if self.captured is None:
            self.captured = {}
        if self.field_spans is None:
            self.field_spans = {}
        if self.overflowed is None:
            self.overflowed = set()
        if self.overflow_done is None:
            self.overflow_done = set()
        if self.overflow_unverified is None:
            self.overflow_unverified = set()
        if self.overflow_sub_state is None:
            self.overflow_sub_state = {}


def _stream_extract_object_fields(
    handle: Any,
    line_start: int,
    *,
    want_fields: frozenset[str],
    deadline: float | None = None,
    compute_line_hash: bool = False,
    track_payload_span: bool = False,
    multiline: bool = False,
    cursor: _StreamLineCursor | None = None,
    prefix_hasher: Any = None,
    validate_json: bool = False,
) -> tuple[dict[str, Any] | None, int, bool, bool, str | None, tuple[int, int] | None, _StreamLineCursor | None]:
    """Stream one JSON object starting at ``line_start`` in 256 KiB chunks, with optional resumable
    ``cursor`` across poll slices and overflow sub-field extraction.

    Returns ``(fields_or_None, next_offset, reached_end_of_line, timed_out, line_sha, payload_span, cursor_or_None)``.
    Never advances ``next_offset`` past an incomplete JSONL line lacking a trailing newline."""
    if cursor is not None and cursor.line_start == line_start:
        cur = cursor
    else:
        cur = _StreamLineCursor(
            line_start=line_start,
            file_pos=line_start,
            hasher=hashlib.sha256() if compute_line_hash else None,
            prefix_hasher=prefix_hasher.copy() if prefix_hasher is not None else None,
            json_validator=_StreamingJsonValidator() if validate_json else None,
        )
    handle.seek(cur.file_pos)

    def _finish_value(end_file_pos: int) -> None:
        if cur.capturing:
            if cur.val_start is not None:
                cur.field_spans[cur.current_key] = (cur.val_start, end_file_pos)
            if cur.val_overflow:
                cur.overflowed.add(cur.current_key)
            else:
                cur.captured[cur.current_key] = bytes(cur.val_buf).strip()
        if track_payload_span and cur.current_key == "payload" and cur.payload_start is not None:
            cur.payload_span = (cur.payload_start, end_file_pos)
            cur.payload_start = None
        cur.capturing = False
        cur.val_buf = bytearray()
        cur.val_start = None
        cur.val_overflow = False

    saw_newline = cur.saw_newline
    chunk_sz = 32768 if deadline is not None else _STREAM_CHUNK_BYTES
    steps = 0
    if not cur.line_complete:
        handle.seek(cur.file_pos)
    while not cur.line_complete:
        if deadline is not None and time.monotonic() >= deadline:
            return None, line_start, False, True, None, None, cur
        chunk_start = cur.file_pos
        chunk = handle.read(chunk_sz)
        if not chunk:
            break
        nl = -1 if multiline else chunk.find(b"\n")
        if nl >= 0:
            segment = chunk[:nl]
            saw_newline = True
            eof_or_nl = True
        else:
            segment = chunk
            eof_or_nl = False
        seg_len = len(segment)
        pos = 0
        paused_mid_chunk = False
        while pos < seg_len and cur.state != "BAD":
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                paused_mid_chunk = True
                break
            if cur.state == "START":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 123:  # '{'
                    cur.saw_content = True
                    cur.depth = 1
                    cur.state = "EXPECT_KEY"
                    pos += 1
                else:
                    cur.state = "BAD"
                    break
            elif cur.state == "EXPECT_KEY":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                ch = segment[pos]
                if ch == 125:  # '}'
                    cur.depth = 0
                    cur.state = "AFTER_OBJ"
                    pos += 1
                elif ch == 34:  # '"'
                    cur.key_buf = bytearray()
                    cur.escaped = False
                    cur.state = "IN_KEY"
                    pos += 1
                else:
                    cur.state = "BAD"
                    break
            elif cur.state == "IN_KEY":
                start_k = pos
                pos, still_in, cur.escaped = _scan_json_string_end(segment, pos, cur.escaped)
                if len(cur.key_buf) < 4096:
                    end_k = pos - 1 if not still_in else pos
                    cur.key_buf.extend(segment[start_k:end_k])
                if not still_in:
                    try:
                        cur.current_key = json.loads(b'"' + bytes(cur.key_buf) + b'"')
                    except ValueError:
                        cur.current_key = cur.key_buf.decode("utf-8", errors="replace")
                    cur.state = "EXPECT_COLON"
            elif cur.state == "EXPECT_COLON":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                if segment[pos] == 58:  # ':'
                    cur.state = "EXPECT_VAL"
                    pos += 1
                else:
                    cur.state = "BAD"
                    break
            elif cur.state == "EXPECT_VAL":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos >= seg_len:
                    break
                cur.capturing = cur.current_key in want_fields
                cur.val_buf = bytearray()
                cur.val_start = chunk_start + pos if cur.capturing else None
                cur.val_overflow = False
                if track_payload_span and cur.current_key == "payload":
                    cur.payload_start = chunk_start + pos
                cur.in_string = False
                cur.escaped = False
                cur.state = "IN_VAL"
            elif cur.state == "IN_VAL":
                if cur.in_string:
                    start_s = pos
                    pos, cur.in_string, cur.escaped = _scan_json_string_end(segment, pos, cur.escaped)
                    if cur.capturing and not cur.val_overflow:
                        if len(cur.val_buf) + (pos - start_s) <= _STREAM_MAX_FIELD_BYTES:
                            cur.val_buf.extend(segment[start_s:pos])
                        else:
                            cur.val_overflow = True
                    continue
                ch = segment[pos]
                if ch == 34:  # '"'
                    cur.in_string = True
                    cur.escaped = False
                    if cur.capturing and not cur.val_overflow:
                        if len(cur.val_buf) + 1 <= _STREAM_MAX_FIELD_BYTES:
                            cur.val_buf.append(ch)
                        else:
                            cur.val_overflow = True
                    pos += 1
                elif ch in (123, 91):  # '{' or '['
                    cur.depth += 1
                    if cur.capturing and not cur.val_overflow:
                        if len(cur.val_buf) + 1 <= _STREAM_MAX_FIELD_BYTES:
                            cur.val_buf.append(ch)
                        else:
                            cur.val_overflow = True
                    pos += 1
                elif ch in (125, 93):  # '}' or ']'
                    if cur.depth == 1 and ch == 125:
                        _finish_value(chunk_start + pos)
                        cur.depth = 0
                        cur.state = "AFTER_OBJ"
                        pos += 1
                    else:
                        cur.depth -= 1
                        if cur.depth < 1:
                            cur.state = "BAD"
                            break
                        if cur.capturing and not cur.val_overflow:
                            if len(cur.val_buf) + 1 <= _STREAM_MAX_FIELD_BYTES:
                                cur.val_buf.append(ch)
                            else:
                                cur.val_overflow = True
                        pos += 1
                elif ch == 44 and cur.depth == 1:  # ','
                    _finish_value(chunk_start + pos)
                    cur.state = "EXPECT_KEY"
                    pos += 1
                else:
                    start_p = pos
                    m = (_STRUCT_WITH_COMMA_RE if cur.depth == 1 else _STRUCT_NO_COMMA_RE).search(segment, pos + 1)
                    pos = m.start() if m is not None else seg_len
                    if cur.capturing and not cur.val_overflow:
                        if _append_compact_outside_string(cur.val_buf, segment[start_p:pos], _STREAM_MAX_FIELD_BYTES):
                            cur.val_overflow = True
            elif cur.state == "AFTER_OBJ":
                pos = _skip_ws_in_chunk(segment, pos)
                if pos < seg_len:
                    cur.state = "BAD"
                    break
        if paused_mid_chunk:
            consumed = segment[:pos]
            if cur.json_validator is not None and consumed:
                if not cur.json_validator.feed(consumed):
                    cur.state = "BAD"
            if cur.prefix_hasher is not None and consumed:
                cur.prefix_hasher.update(consumed)
            if cur.hasher is not None and consumed:
                cur.hasher.update(consumed)
            cur.file_pos = chunk_start + pos
            handle.seek(cur.file_pos)
            return None, line_start, False, True, None, None, cur
        if cur.json_validator is not None and segment and cur.state != "BAD":
            if not cur.json_validator.feed(segment):
                cur.state = "BAD"
        raw_consumed = chunk[:nl + 1] if eof_or_nl else chunk
        if cur.prefix_hasher is not None and raw_consumed:
            cur.prefix_hasher.update(raw_consumed)
        if cur.hasher is not None and segment:
            cur.hasher.update(segment)
        next_offset = chunk_start + (nl + 1 if eof_or_nl else len(chunk))
        cur.file_pos = next_offset
        if eof_or_nl:
            cur.line_complete = True
            cur.saw_newline = saw_newline
            handle.seek(next_offset)
            break
    if (not cur.saw_content or cur.state != "AFTER_OBJ" or cur.depth != 0
            or (cur.json_validator is not None and not cur.json_validator.finish())):
        if cur.saw_newline or multiline:
            return None, cur.file_pos, True, False, None, None, None
        # Partial trailing line still being written (no newline at EOF): keep committed offset at line_start.
        return None, line_start, True, False, None, None, None
    if cur.parsed_base is None:
        parsed: dict[str, Any] = {}
        for key, raw_val in cur.captured.items():
            try:
                parsed[key] = json.loads(raw_val.decode("utf-8", errors="replace"))
            except ValueError:
                cur.overflowed.add(key)
        cur.parsed_base = parsed
    else:
        parsed = cur.parsed_base
    if cur.overflowed:
        unverified, ov_to = _resolve_overflow_fields(
            handle, parsed, cur.field_spans, cur.overflowed, deadline=deadline,
            done=cur.overflow_done, unverified_acc=cur.overflow_unverified,
            sub_state=cur.overflow_sub_state,
        )
        handle.seek(cur.file_pos)
        if ov_to:
            return None, line_start, False, True, None, None, cur
        if unverified:
            parsed["_overflow_fields"] = sorted(unverified)
    line_sha = cur.hasher.hexdigest() if cur.hasher is not None else None
    return parsed, cur.file_pos, True, False, line_sha, cur.payload_span, cur


def _trim_span_ws_step(handle: Any, start: int, end: int, *, left_done: bool = False,
                       deadline: float | None = None) -> tuple[int, int, bool, bool]:
    """Advance whitespace trimming of ``[start, end)`` in 64 KiB chunks, returning
    ``(s, e, left_done, timed_out)`` so callers can resume without repeating prior work."""
    s, e = start, end
    chunk_sz = 65536
    if not left_done:
        while s < e:
            if deadline is not None and time.monotonic() >= deadline:
                return s, e, False, True
            handle.seek(s)
            chunk = handle.read(min(chunk_sz, e - s))
            if not chunk:
                break
            m = _NON_WS_RE.search(chunk)
            if m is not None:
                s += m.start()
                break
            s += len(chunk)
        left_done = True
    while e > s:
        if deadline is not None and time.monotonic() >= deadline:
            return s, e, True, True
        read_len = min(chunk_sz, e - s)
        handle.seek(e - read_len)
        chunk = handle.read(read_len)
        if not chunk:
            break
        stripped_len = len(chunk.rstrip(b" \t\r\n"))
        if stripped_len > 0:
            e = (e - read_len) + stripped_len
            break
        e -= read_len
    return s, e, True, False


def _trim_span_ws_resumable(handle: Any, start: int, end: int, *,
                            deadline: float | None = None,
                            state: dict[str, Any] | None = None,
                            state_key: str = "") -> tuple[int, int, bool]:
    """Resumably trim ASCII JSON whitespace from ``[start, end)``, checkpointing ``(s, e, left_done)``
    in ``state[state_key]`` across tight poll slices so large whitespace padding makes strict progress."""
    if state is not None and state_key and state_key in state:
        s0, e0, left_done, done_flag = state[state_key]
        if done_flag:
            return s0, e0, False
    else:
        s0, e0, left_done = start, end, False
    s, e, left_done, timed_out = _trim_span_ws_step(handle, s0, e0, left_done=left_done, deadline=deadline)
    if state is not None and state_key:
        state[state_key] = (s, e, left_done, not timed_out)
    return s, e, timed_out


def _trim_span_ws_checked(handle: Any, start: int, end: int, *,
                          deadline: float | None = None) -> tuple[int, int, bool]:
    """Trim leading and trailing ASCII JSON whitespace from ``[start, end)`` in 64 KiB chunks."""
    s, e, _, timed_out = _trim_span_ws_step(handle, start, end, left_done=False, deadline=deadline)
    return s, e, timed_out


def _trim_span_ws(handle: Any, start: int, end: int) -> tuple[int, int]:
    s, e, _ = _trim_span_ws_checked(handle, start, end)
    return s, e


def _hash_file_span(handle: Any, start: int, end: int, *, deadline: float | None = None) -> tuple[str | None, bool]:
    """Stream-hash trimmed file byte range ``[start, end)`` in chunks with deadline checks."""
    s, e, ws_to = _trim_span_ws_checked(handle, start, end, deadline=deadline)
    if ws_to:
        return None, True
    hasher = hashlib.sha256()
    cur = s
    handle.seek(cur)
    while cur < e:
        if deadline is not None and time.monotonic() >= deadline:
            return None, True
        chunk = handle.read(min(_STREAM_CHUNK_BYTES, e - cur))
        if not chunk:
            break
        hasher.update(chunk)
        cur += len(chunk)
    return hasher.hexdigest(), False


@dataclass
class _ObjectSpanCursor:
    start: int
    end: int
    pos_in_file: int
    state: str = "START"
    depth: int = 0
    in_string: bool = False
    escaped: bool = False
    key_start: int = 0
    key_buf: bytearray = None  # type: ignore[assignment]
    key_truncated: bool = False
    current_key: str = ""
    val_start: int = 0
    spans: dict[str, tuple[int, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.key_buf is None:
            self.key_buf = bytearray()
        if self.spans is None:
            self.spans = {}


def _scan_object_key_spans_resumable(
    handle: Any,
    start: int,
    end: int,
    *,
    deadline: float | None = None,
    cursor: _ObjectSpanCursor | None = None,
) -> tuple[dict[str, tuple[int, int]] | None, bool, _ObjectSpanCursor | None]:
    if cursor is not None and cursor.start == start and cursor.end == end:
        c = cursor
    else:
        c = _ObjectSpanCursor(start=start, end=end, pos_in_file=start)
    handle.seek(c.pos_in_file)
    chunk_sz = 32768 if deadline is not None else _STREAM_CHUNK_BYTES
    steps = 0
    while c.pos_in_file < end and c.state not in ("BAD", "DONE"):
        if deadline is not None and time.monotonic() >= deadline:
            return None, True, c
        chunk = handle.read(min(chunk_sz, end - c.pos_in_file))
        if not chunk:
            break
        n = len(chunk)
        i = 0
        while i < n and c.state not in ("BAD", "DONE"):
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                c.pos_in_file += i
                return None, True, c
            if c.state == "START":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 123:
                    c.depth = 1
                    c.state = "EXPECT_KEY"
                    i += 1
                else:
                    c.state = "BAD"
            elif c.state == "EXPECT_KEY":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 125:
                    c.depth = 0
                    c.state = "DONE"
                    i += 1
                elif chunk[i] == 34:
                    c.key_start = c.pos_in_file + i
                    c.key_buf = bytearray()
                    c.key_truncated = False
                    c.escaped = False
                    c.state = "IN_KEY"
                    i += 1
                else:
                    c.state = "BAD"
            elif c.state == "IN_KEY":
                sk = i
                i, still_in, c.escaped = _scan_json_string_end(chunk, i, c.escaped)
                part = chunk[sk:(i - 1 if not still_in else i)]
                if not c.key_truncated:
                    if len(c.key_buf) + len(part) <= 4096:
                        c.key_buf.extend(part)
                    else:
                        c.key_truncated = True
                if not still_in:
                    if not c.key_truncated:
                        try:
                            c.current_key = json.loads(b'"' + bytes(c.key_buf) + b'"')
                        except ValueError:
                            c.state = "BAD"
                            break
                    else:
                        key_end = c.pos_in_file + i
                        saved_pos = handle.tell()
                        full_key, key_to = _decode_json_string_full(
                            handle, c.key_start, key_end, deadline=deadline,
                        )
                        handle.seek(saved_pos)
                        if key_to:
                            c.pos_in_file = c.key_start
                            c.state = "EXPECT_KEY"
                            return None, True, c
                        if full_key is None:
                            c.state = "BAD"
                            break
                        c.current_key = full_key
                    c.state = "EXPECT_COLON"
            elif c.state == "EXPECT_COLON":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 58:
                    c.state = "EXPECT_VAL"
                    i += 1
                else:
                    c.state = "BAD"
            elif c.state == "EXPECT_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                c.val_start = c.pos_in_file + i
                c.in_string = False
                c.escaped = False
                c.state = "IN_VAL"
            elif c.state == "IN_VAL":
                if c.in_string:
                    i, c.in_string, c.escaped = _scan_json_string_end(chunk, i, c.escaped)
                    continue
                ch = chunk[i]
                if ch == 34:
                    c.in_string = True
                    c.escaped = False
                    i += 1
                elif ch in (123, 91):
                    c.depth += 1
                    i += 1
                elif ch in (125, 93):
                    if c.depth == 1 and ch == 125:
                        c.spans[c.current_key] = (c.val_start, c.pos_in_file + i)
                        c.depth = 0
                        c.state = "DONE"
                        i += 1
                    else:
                        c.depth -= 1
                        if c.depth < 1:
                            c.state = "BAD"
                            break
                        i += 1
                elif ch == 44 and c.depth == 1:
                    c.spans[c.current_key] = (c.val_start, c.pos_in_file + i)
                    c.state = "EXPECT_KEY"
                    i += 1
                else:
                    m = (_STRUCT_WITH_COMMA_RE if c.depth == 1 else _STRUCT_NO_COMMA_RE).search(chunk, i + 1)
                    i = m.start() if m is not None else n
        c.pos_in_file += len(chunk)
    return (c.spans, False, None) if c.state == "DONE" else (None, False, None)


def _scan_object_key_spans(handle: Any, start: int, end: int, *,
                           deadline: float | None = None) -> tuple[dict[str, tuple[int, int]] | None, bool]:
    spans, timed_out, _ = _scan_object_key_spans_resumable(handle, start, end, deadline=deadline)
    return spans, timed_out


def _scan_array_item_spans(handle: Any, start: int, end: int, *,
                           deadline: float | None = None) -> tuple[list[tuple[int, int]] | None, bool]:
    handle.seek(start)
    pos_in_file = start
    state = "START"
    depth = 0
    in_string = False
    escaped = False
    val_start = 0
    items: list[tuple[int, int]] = []
    chunk_sz = 32768 if deadline is not None else _STREAM_CHUNK_BYTES
    steps = 0
    while pos_in_file < end and state != "BAD":
        if deadline is not None and time.monotonic() >= deadline:
            return None, True
        chunk = handle.read(min(chunk_sz, end - pos_in_file))
        if not chunk:
            break
        n = len(chunk)
        i = 0
        while i < n and state != "BAD":
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                return None, True
            if state == "START":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 91:  # '['
                    depth = 1
                    state = "EXPECT_VAL"
                    i += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 93:  # ']'
                    depth = 0
                    state = "DONE"
                    i += 1
                else:
                    val_start = pos_in_file + i
                    in_string = False
                    escaped = False
                    state = "IN_VAL"
            elif state == "IN_VAL":
                if in_string:
                    i, in_string, escaped = _scan_json_string_end(chunk, i, escaped)
                    continue
                ch = chunk[i]
                if ch == 34:
                    in_string = True
                    escaped = False
                    i += 1
                elif ch in (123, 91):
                    depth += 1
                    i += 1
                elif ch in (125, 93):
                    if depth == 1 and ch == 93:
                        items.append((val_start, pos_in_file + i))
                        depth = 0
                        state = "DONE"
                        i += 1
                    else:
                        depth -= 1
                        if depth < 1:
                            state = "BAD"
                            break
                        i += 1
                elif ch == 44 and depth == 1:
                    items.append((val_start, pos_in_file + i))
                    state = "EXPECT_VAL"
                    i += 1
                else:
                    m = (_STRUCT_WITH_COMMA_RE if depth == 1 else _STRUCT_NO_COMMA_RE).search(chunk, i + 1)
                    i = m.start() if m is not None else n
            elif state == "DONE":
                break
        pos_in_file += len(chunk)
    return (items, False) if state == "DONE" else (None, False)


class _StreamKeyDeadlineError(Exception):
    pass


def _digest_and_prefix_json_string(
    handle: Any,
    str_start: int,
    str_end: int,
    *,
    prefix_chars: int = 256,
    deadline: float | None = None,
) -> tuple[str | None, str | None, bool]:
    """Stream-decode JSON string ``[str_start, str_end)`` in 32 KiB chunks to obtain its leading
    decoded prefix and exact UTF-8 SHA-256 without allocating a multi-megabyte ``str``."""
    hasher = hashlib.sha256()
    prefix_parts: list[str] = []
    prefix_len = 0
    saw_any = False
    for piece, chunk_to in _iter_unescaped_json_string_chunks(handle, str_start, str_end, deadline=deadline):
        if chunk_to:
            return None, None, True
        if piece is None:
            return None, None, False
        saw_any = True
        hasher.update(piece)
        if prefix_len < prefix_chars and piece:
            text = piece.decode("utf-8", errors="surrogatepass")
            need = prefix_chars - prefix_len
            prefix_parts.append(text[:need])
            prefix_len += min(len(text), need)
    if not saw_any:
        s, e, ws_to = _trim_span_ws_checked(handle, str_start, str_end, deadline=deadline)
        if ws_to:
            return None, None, True
        if e - s == 2:
            handle.seek(s)
            if handle.read(2) == b'""':
                return "", hashlib.sha256(b"").hexdigest(), False
        return None, None, False
    return "".join(prefix_parts), hasher.hexdigest(), False


def _compare_json_string_key_entries(
    handle: Any,
    left: tuple[str | None, str, str, int, int],
    right: tuple[str | None, str, str, int, int],
    *,
    deadline: float | None = None,
) -> int:
    """Compare two object-key descriptors ``(small_str_or_None, prefix, sha256, key_start, key_end)``
    in exact Python ``str`` (Unicode code-point) order without materializing huge strings."""
    if deadline is not None and time.monotonic() >= deadline:
        raise _StreamKeyDeadlineError()
    l_str, l_pref, l_sha, l_ks, l_ke = left
    r_str, r_pref, r_sha, r_ks, r_ke = right
    if l_str is not None and r_str is not None:
        return -1 if l_str < r_str else (1 if l_str > r_str else 0)
    if l_sha == r_sha:
        return 0
    if l_pref != r_pref:
        min_len = min(len(l_pref), len(r_pref))
        if l_pref[:min_len] != r_pref[:min_len]:
            return -1 if l_pref[:min_len] < r_pref[:min_len] else 1
        if l_str is not None and len(l_str) == len(l_pref) and len(r_pref) > len(l_str):
            return -1
        if r_str is not None and len(r_str) == len(r_pref) and len(l_pref) > len(r_str):
            return 1

    def _iter_text(entry: tuple[str | None, str, str, int, int]) -> Iterator[str]:
        s_val, _, _, ks, ke = entry
        if s_val is not None:
            if s_val:
                yield s_val
            return
        dec = codecs.getincrementaldecoder("utf-8")("surrogatepass")
        for piece, chunk_to in _iter_unescaped_json_string_chunks(handle, ks, ke, deadline=deadline):
            if chunk_to:
                raise _StreamKeyDeadlineError()
            if piece is None:
                return
            if piece:
                out = dec.decode(piece, False)
                if out:
                    yield out
        tail = dec.decode(b"", True)
        if tail:
            yield tail

    it_l = _iter_text(left)
    it_r = _iter_text(right)
    buf_l = ""
    buf_r = ""
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            raise _StreamKeyDeadlineError()
        if not buf_l:
            buf_l = next(it_l, "")
        if not buf_r:
            buf_r = next(it_r, "")
        if not buf_l and not buf_r:
            return 0
        if not buf_l:
            return -1
        if not buf_r:
            return 1
        take = min(len(buf_l), len(buf_r))
        if buf_l[:take] != buf_r[:take]:
            return -1 if buf_l[:take] < buf_r[:take] else 1
        buf_l = buf_l[take:]
        buf_r = buf_r[take:]


def _scan_canonical_object_entries(
    handle: Any,
    start: int,
    end: int,
    *,
    deadline: float | None = None,
) -> tuple[list[tuple[str | None, str, str, int, int, int, int]] | None, bool]:
    """Scan top-level key/value spans of a JSON object without materializing huge (>4 KiB) keys.
    Returns ``(entries, timed_out)`` where each entry is
    ``(small_key_or_None, prefix256, key_utf8_sha256, key_start, key_end, val_start, val_end)``,
    deduplicated with JSON last-key-wins semantics."""
    handle.seek(start)
    pos_in_file = start
    state = "START"
    depth = 0
    in_string = False
    escaped = False
    key_start = 0
    key_end = 0
    key_buf = bytearray()
    key_truncated = False
    cur_small: str | None = None
    cur_pref = ""
    cur_sha = ""
    val_start = 0
    by_identity: dict[tuple[bool, str], tuple[str | None, str, str, int, int, int, int]] = {}
    chunk_sz = 32768 if deadline is not None else _STREAM_CHUNK_BYTES
    steps = 0
    while pos_in_file < end and state not in ("BAD", "DONE"):
        if deadline is not None and time.monotonic() >= deadline:
            return None, True
        chunk = handle.read(min(chunk_sz, end - pos_in_file))
        if not chunk:
            break
        n = len(chunk)
        i = 0
        while i < n and state not in ("BAD", "DONE"):
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                return None, True
            if state == "START":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 123:
                    depth = 1
                    state = "EXPECT_KEY"
                    i += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_KEY":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 125:
                    depth = 0
                    state = "DONE"
                    i += 1
                elif chunk[i] == 34:
                    key_start = pos_in_file + i
                    key_buf = bytearray()
                    key_truncated = False
                    escaped = False
                    state = "IN_KEY"
                    i += 1
                else:
                    state = "BAD"
            elif state == "IN_KEY":
                sk = i
                i, still_in, escaped = _scan_json_string_end(chunk, i, escaped)
                part = chunk[sk:(i - 1 if not still_in else i)]
                if not key_truncated:
                    if len(key_buf) + len(part) <= 4096:
                        key_buf.extend(part)
                    else:
                        key_truncated = True
                if not still_in:
                    key_end = pos_in_file + i
                    if not key_truncated:
                        try:
                            cur_small = json.loads(b'"' + bytes(key_buf) + b'"')
                        except ValueError:
                            state = "BAD"
                            break
                        cur_pref = cur_small[:256]
                        cur_sha = ""
                    else:
                        saved_pos = handle.tell()
                        pref, ksha, key_to = _digest_and_prefix_json_string(
                            handle, key_start, key_end, deadline=deadline,
                        )
                        handle.seek(saved_pos)
                        if key_to:
                            return None, True
                        if pref is None or ksha is None:
                            state = "BAD"
                            break
                        cur_small = None
                        cur_pref = pref
                        cur_sha = ksha
                    state = "EXPECT_COLON"
            elif state == "EXPECT_COLON":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 58:
                    state = "EXPECT_VAL"
                    i += 1
                else:
                    state = "BAD"
            elif state == "EXPECT_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                val_start = pos_in_file + i
                in_string = False
                escaped = False
                state = "IN_VAL"
            elif state == "IN_VAL":
                if in_string:
                    i, in_string, escaped = _scan_json_string_end(chunk, i, escaped)
                    continue
                ch = chunk[i]
                if ch == 34:
                    in_string = True
                    escaped = False
                    i += 1
                elif ch in (123, 91):
                    depth += 1
                    i += 1
                elif ch in (125, 93):
                    if depth == 1 and ch == 125:
                        val_end = pos_in_file + i
                        ident = (False, cur_small) if cur_small is not None else (True, cur_sha)
                        if cur_small is not None and not cur_sha:
                            # Defer sha unless needed for collision with a huge key (impossible since len <= 4096).
                            pass
                        by_identity[ident] = (cur_small, cur_pref, cur_sha, key_start, key_end, val_start, val_end)
                        depth = 0
                        state = "DONE"
                        i += 1
                    else:
                        depth -= 1
                        if depth < 1:
                            state = "BAD"
                            break
                        i += 1
                elif ch == 44 and depth == 1:
                    val_end = pos_in_file + i
                    ident = (False, cur_small) if cur_small is not None else (True, cur_sha)
                    by_identity[ident] = (cur_small, cur_pref, cur_sha, key_start, key_end, val_start, val_end)
                    state = "EXPECT_KEY"
                    i += 1
                else:
                    m = (_STRUCT_WITH_COMMA_RE if depth == 1 else _STRUCT_NO_COMMA_RE).search(chunk, i + 1)
                    i = m.start() if m is not None else n
        pos_in_file += len(chunk)
    if state != "DONE":
        return None, False
    return list(by_identity.values()), False


def _stream_canonical_span_into(
    hasher: Any,
    handle: Any,
    start: int,
    end: int,
    *,
    capture_depth: int = 0,
    deadline: float | None = None,
) -> tuple[bool, bool, dict[str, Any]]:
    """Feed canonical ``json.dumps(..., sort_keys=True, separators=(",", ":"))`` bytes for JSON
    value span ``[start, end)`` directly into ``hasher`` without materializing huge media strings
    or huge object keys."""
    if deadline is not None and time.monotonic() >= deadline:
        return False, True, {}
    s, e, ws_to = _trim_span_ws_checked(handle, start, end, deadline=deadline)
    if ws_to:
        return False, True, {}
    size = e - s
    if size <= 0:
        return False, False, {}
    if size <= _STREAM_LINE_THRESHOLD:
        handle.seek(s)
        raw = handle.read(size)
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            return False, False, {}
        execution._stream_canonical_json(hasher, obj)
        if deadline is not None and time.monotonic() >= deadline:
            return False, True, {}
        return True, False, (obj if (capture_depth > 0 and isinstance(obj, dict)) else {})
    handle.seek(s)
    first_b = handle.read(1)
    handle.seek(e - 1)
    last_b = handle.read(1)
    if first_b == b'"' and last_b == b'"':
        ok, timed_out = _stream_canonical_json_string(hasher, handle, s + 1, e - 1, deadline=deadline)
        return ok, timed_out, {}
    if first_b == b"{" and last_b == b"}":
        entries, timed_out = _scan_canonical_object_entries(handle, s, e, deadline=deadline)
        if timed_out:
            return False, True, {}
        if entries is None:
            return False, False, {}
        if len(entries) > 1:
            if all(entry[0] is not None for entry in entries):
                entries.sort(key=lambda item: item[0] or "")
            else:
                # Re-deduplicate in case a small escaped string had same decoded text as a huge >4 KiB encoded key.
                by_sha: dict[str, tuple[str | None, str, str, int, int, int, int]] = {}
                for entry in entries:
                    if deadline is not None and time.monotonic() >= deadline:
                        return False, True, {}
                    s_val, pref, ksha, ks, ke, vs, ve = entry
                    if not ksha and s_val is not None:
                        ksha = hashlib.sha256(s_val.encode("utf-8", errors="surrogatepass")).hexdigest()
                    by_sha[ksha] = (s_val, pref, ksha, ks, ke, vs, ve)
                entries = list(by_sha.values())
                from functools import cmp_to_key
                try:
                    entries.sort(key=cmp_to_key(
                        lambda a, b: _compare_json_string_key_entries(handle, a[:5], b[:5], deadline=deadline)
                    ))
                except _StreamKeyDeadlineError:
                    return False, True, {}
        small_payload: dict[str, Any] = {}
        hasher.update(b"{")
        for idx, (s_val, _pref, _ksha, ks, ke, vs, ve) in enumerate(entries):
            if deadline is not None and time.monotonic() >= deadline:
                return False, True, {}
            if idx:
                hasher.update(b",")
            if s_val is not None:
                hasher.update(json.dumps(s_val, ensure_ascii=True).encode("ascii"))
            else:
                key_ok, key_to = _stream_canonical_json_string(hasher, handle, ks + 1, ke - 1, deadline=deadline)
                if not key_ok:
                    return False, key_to, {}
            hasher.update(b":")
            vs_t, ve_t, val_ws_to = _trim_span_ws_checked(handle, vs, ve, deadline=deadline)
            if val_ws_to:
                return False, True, {}
            if (s_val is not None and capture_depth > 0 and (ve_t - vs_t) <= _STREAM_LINE_THRESHOLD
                    and (len(small_payload) < 256 or s_val in _CONTROL_REQUEST_KEYS)):
                handle.seek(vs_t)
                raw_v = handle.read(ve_t - vs_t)
                try:
                    val = json.loads(raw_v.decode("utf-8", errors="replace"))
                except ValueError:
                    return False, False, {}
                small_payload[s_val] = val
                execution._stream_canonical_json(hasher, val)
            else:
                next_depth = capture_depth - 1 if (s_val is not None and capture_depth > 1) else 0
                ok, sub_to, sub_small = _stream_canonical_span_into(
                    hasher, handle, vs_t, ve_t, capture_depth=next_depth, deadline=deadline,
                )
                if not ok:
                    return False, sub_to, small_payload
                if s_val is not None and next_depth > 0 and sub_small:
                    small_payload[s_val] = sub_small
        if deadline is not None and time.monotonic() >= deadline:
            return False, True, {}
        hasher.update(b"}")
        return True, False, small_payload
    if first_b == b"[" and last_b == b"]":
        items, timed_out = _scan_array_item_spans(handle, s, e, deadline=deadline)
        if timed_out:
            return False, True, {}
        if items is None:
            return False, False, {}
        hasher.update(b"[")
        for idx, (vs, ve) in enumerate(items):
            if deadline is not None and time.monotonic() >= deadline:
                return False, True, {}
            if idx:
                hasher.update(b",")
            ok, sub_to, _ = _stream_canonical_span_into(hasher, handle, vs, ve, deadline=deadline)
            if not ok:
                return False, sub_to, {}
        if deadline is not None and time.monotonic() >= deadline:
            return False, True, {}
        hasher.update(b"]")
        return True, False, {}
    return False, False, {}


def _canonical_sha_of_json_span(handle: Any, start: int, end: int, *,
                                deadline: float | None = None) -> tuple[str | None, bool, dict[str, Any]]:
    """Compute canonical ``json.dumps(..., sort_keys=True, separators=(",", ":"))`` SHA-256 of a JSON
    object span ``[start, end)`` without materializing multi-megabyte strings.
    Returns ``(hex_digest_or_None, timed_out, small_payload)``."""
    hasher = hashlib.sha256()
    ok, timed_out, small_payload = _stream_canonical_span_into(
        hasher, handle, start, end, capture_depth=2, deadline=deadline,
    )
    if not ok:
        return None, timed_out, small_payload
    return hasher.hexdigest(), False, small_payload


def _raw_record_key_from_meta(meta: Mapping[str, Any] | None, fallback_hash: str) -> str:
    m = meta if isinstance(meta, Mapping) else {}
    if m.get("x_request_id"):
        return f"xid:{execution.normalize_sample_id(m['x_request_id'])}"
    if m.get("conversation_id") is not None:
        cid = execution.normalize_sample_id(m["conversation_id"])
        return f"cid:{cid}:{m.get('session_num')}:{m.get('turn_index')}:{m.get('benchmark_phase')}"
    return f"sha:{fallback_hash}"


def _meta_has_identity(meta: Any) -> bool:
    return isinstance(meta, Mapping) and (bool(meta.get("x_request_id")) or meta.get("conversation_id") is not None)


def _iter_jsonl_summaries_resumable(
    path: Path,
    *,
    start_offset: int = 0,
    want_fields: frozenset[str] = frozenset({"status", "error", "metadata"}),
    deadline: float | None = None,
    compute_line_hash: bool = False,
    lazy_line_hash: bool = False,
    cursor: _StreamLineCursor | None = None,
    prefix_hasher: Any = None,
    strict_malformed: bool = False,
    malformed_out: list[int] | None = None,
) -> tuple[list[tuple[dict[str, Any], str | None, int]], int, bool, bool, _StreamLineCursor | None, Any]:
    """Incrementally scan complete JSONL object lines in ``path`` starting at ``start_offset`` with
    optional intra-line ``cursor`` persistence and running ``prefix_hasher`` over ``[0, offset)``.
    When ``strict_malformed=True``, any corrupt, non-object, or trailing truncated record returns ``ok=False``."""
    entries: list[tuple[dict[str, Any], str | None, int]] = []
    offset = start_offset
    active_cursor = cursor if (cursor is not None and cursor.line_start == start_offset) else None
    cur_prefix_hash = prefix_hasher
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    return entries, offset, False, True, active_cursor, cur_prefix_hash
                line_start = offset if active_cursor is not None else handle.tell()
                if active_cursor is None:
                    probe = handle.readline(_STREAM_LINE_THRESHOLD + 1)
                    if not probe:
                        return entries, offset, True, True, None, cur_prefix_hash
                    if len(probe) <= _STREAM_LINE_THRESHOLD:
                        stripped = probe.strip()
                        if not stripped:
                            if probe.endswith(b"\n"):
                                if cur_prefix_hash is not None:
                                    cur_prefix_hash.update(probe)
                                offset = handle.tell()
                                continue
                            return entries, offset, True, True, None, cur_prefix_hash
                        if not strict_malformed and not probe.endswith(b"\n"):
                            return entries, offset, True, True, None, cur_prefix_hash
                        try:
                            parsed = json.loads(stripped.decode("utf-8", errors="replace"))
                        except ValueError:
                            if probe.endswith(b"\n") and malformed_out is not None:
                                malformed_out.append(line_start)
                            if strict_malformed:
                                return entries, offset, False, False, None, cur_prefix_hash
                            if probe.endswith(b"\n"):
                                if cur_prefix_hash is not None:
                                    cur_prefix_hash.update(probe)
                                offset = handle.tell()
                                continue
                            return entries, offset, True, True, None, cur_prefix_hash
                        if not isinstance(parsed, dict):
                            if malformed_out is not None:
                                malformed_out.append(line_start)
                            if strict_malformed:
                                return entries, offset, False, False, None, cur_prefix_hash
                            if cur_prefix_hash is not None:
                                cur_prefix_hash.update(probe)
                            offset = handle.tell()
                            continue
                        if cur_prefix_hash is not None:
                            cur_prefix_hash.update(probe)
                        offset = handle.tell()
                        need_hash = compute_line_hash or (lazy_line_hash and not _meta_has_identity(parsed.get("metadata")))
                        line_sha = hashlib.sha256(stripped).hexdigest() if need_hash else None
                        entries.append((parsed, line_sha, offset))
                        continue
                # Large line (> 32 KiB) or resumed intra-line cursor: stream in chunks without holding full line in memory.
                fields, next_off, _, timed_out, line_sha, _, out_cursor = _stream_extract_object_fields(
                    handle, line_start, want_fields=want_fields, deadline=deadline,
                    compute_line_hash=compute_line_hash, cursor=active_cursor,
                    prefix_hasher=cur_prefix_hash, validate_json=True,
                )
                if timed_out:
                    return entries, offset, False, True, out_cursor, cur_prefix_hash
                active_cursor = None
                if next_off == line_start:
                    # Incomplete large line still being written (no newline at EOF); fail closed if strict_malformed.
                    if strict_malformed:
                        return entries, offset, False, False, None, cur_prefix_hash
                    return entries, offset, True, True, None, cur_prefix_hash
                if fields is None:
                    if malformed_out is not None:
                        malformed_out.append(line_start)
                    if strict_malformed:
                        return entries, offset, False, False, None, cur_prefix_hash
                if fields is not None and lazy_line_hash and line_sha is None and not _meta_has_identity(fields.get("metadata")):
                    line_sha, hash_to = _hash_file_span(handle, line_start, next_off, deadline=deadline)
                    if hash_to:
                        return entries, offset, False, True, None, cur_prefix_hash
                if cur_prefix_hash is not None:
                    if out_cursor is not None and out_cursor.prefix_hasher is not None:
                        cur_prefix_hash = out_cursor.prefix_hasher
                    else:
                        handle.seek(line_start)
                        rem_b = next_off - line_start
                        while rem_b > 0:
                            seg_b = handle.read(min(_STREAM_CHUNK_BYTES, rem_b))
                            if not seg_b:
                                break
                            cur_prefix_hash.update(seg_b)
                            rem_b -= len(seg_b)
                offset = next_off
                handle.seek(offset)
                if fields is not None:
                    entries.append((fields, line_sha, offset))
    except OSError:
        return entries, offset, False, False, active_cursor, cur_prefix_hash


def iter_jsonl_summaries(
    path: Path,
    *,
    start_offset: int = 0,
    want_fields: frozenset[str] = frozenset({"status", "error", "metadata"}),
    deadline: float | None = None,
    compute_line_hash: bool = False,
    lazy_line_hash: bool = False,
    strict_malformed: bool = False,
) -> tuple[list[tuple[dict[str, Any], str | None, int]], int, bool, bool]:
    """Incrementally scan complete JSONL object lines in ``path`` starting at ``start_offset``.

    Returns ``(entries, new_offset, reached_eof, ok)`` where each entry is
    ``(fields_dict, line_sha_or_None, next_offset)``. Never loads multi-megabyte lines whole and
    honors ``deadline`` on every chunk. Returns ``ok=False`` on any ``OSError`` (or malformed/truncated
    record when ``strict_malformed=True``)."""
    entries, new_offset, reached_eof, ok, _, _ = _iter_jsonl_summaries_resumable(
        path, start_offset=start_offset, want_fields=want_fields, deadline=deadline,
        compute_line_hash=compute_line_hash, lazy_line_hash=lazy_line_hash,
        strict_malformed=strict_malformed,
    )
    return entries, new_offset, reached_eof, ok


class FailFastError(RuntimeError):
    """An active run was aborted early by its fail-fast health/stall monitor."""


class ExportFinalizationError(RuntimeError):
    """AIPerf exited cleanly, but its merged export did not cover all shard records within the settle window."""


@dataclass(frozen=True)
class AiperfRun:
    directory: Path
    exit_code: int
    command: list[str]

    def json(self, name: str, *, deadline: float | None = None, strict_deadline: bool = False,
             want_fields: frozenset[str] | None = None) -> dict[str, Any]:
        if deadline is not None and time.monotonic() >= deadline:
            if strict_deadline:
                raise TimeoutError(f"reading {name} exceeded run deadline")
            return {}
        path = self.directory / name
        if not path.is_file():
            return {}
        try:
            st = path.stat()
            if want_fields is not None and (st.st_size > 65536 or (deadline is not None and st.st_size > 16384)):
                with open(path, "rb") as handle:
                    fields, _, _, timed_out, _, _, _ = _stream_extract_object_fields(
                        handle, 0, want_fields=want_fields, deadline=deadline, multiline=True,
                    )
                if timed_out:
                    if strict_deadline:
                        raise TimeoutError(f"reading {name} exceeded run deadline")
                    return {}
                return fields if isinstance(fields, dict) else {}
            if deadline is not None:
                chunks: list[bytes] = []
                with open(path, "rb") as handle:
                    while True:
                        if time.monotonic() >= deadline:
                            if strict_deadline:
                                raise TimeoutError(f"reading {name} exceeded run deadline")
                            return {}
                        part = handle.read(65536)
                        if not part:
                            break
                        chunks.append(part)
                if time.monotonic() >= deadline:
                    if strict_deadline:
                        raise TimeoutError(f"reading {name} exceeded run deadline")
                    return {}
                raw_text = b"".join(chunks).decode("utf-8", errors="replace" if self.exit_code != 0 else "strict")
                data = json.loads(raw_text)
                if time.monotonic() >= deadline:
                    if strict_deadline:
                        raise TimeoutError(f"reading {name} exceeded run deadline")
                    return {}
                return data if isinstance(data, dict) else {}
            data = json.loads(path.read_text(errors="replace" if self.exit_code != 0 else "strict"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            if self.exit_code != 0:
                return {}
            raise

    @property
    def summary(self) -> dict[str, Any]:
        return self.json("profile_export_aiperf.json")

    def raw_records(self, phase: str | None = "profiling") -> list[dict[str, Any]]:
        """The per-request records: the merged export, else the per-processor files AIPerf leaves
        unmerged (for example when every request failed). For nonzero exits (CLI failures or aborts),
        combine any partial merged export with raw shards and deduplicate complete records."""
        try:
            walked = _walk_matching(self.directory)
        except OSError:
            if self.exit_code != 0:
                walked = {"merged": [], "shards": []}
            else:
                raise
        merged = walked["merged"]
        shards = walked["shards"]
        if self.exit_code != 0:
            paths = [*merged, *shards]
        else:
            non_empty_merged = [p for p in merged if p.is_file() and p.stat().st_size > 0]
            paths = non_empty_merged or shards or merged
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        dedup = self.exit_code != 0 and bool(merged and shards)
        errors_mode = "replace" if self.exit_code != 0 else "strict"
        for path in paths:
            try:
                handle = open(path, "rb")
            except OSError:
                if self.exit_code != 0:
                    continue
                raise
            with handle:
                # Binary line iteration splits strictly on b"\n" only (never U+2028/U+0085 inside JSON strings).
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        item = json.loads(stripped.decode("utf-8", errors=errors_mode))
                    except ValueError:
                        if self.exit_code != 0:  # aborted or failed CLI mid-write
                            continue
                        raise
                    if not isinstance(item, dict):
                        continue
                    if phase is not None and (item.get("metadata") or {}).get("benchmark_phase") != phase:
                        continue
                    if dedup:
                        key = _raw_record_key(item)
                        if key in seen:
                            continue
                        seen.add(key)
                    records.append(item)
        return records

    def ledger_records(self, phase: str | None = "profiling", *, deadline: float | None = None,
                       strict_deadline: bool = False) -> list[dict[str, Any]]:
        """Fast ledger reader for ``execution.Session.record()``: streams multi-megabyte lines without
        double-copying payloads while preserving exact ``_request_sha``, nested request controls, and
        error/response timing semantics."""
        def _on_timeout() -> None:
            if strict_deadline:
                raise TimeoutError("ledger recording exceeded run deadline")

        if deadline is not None and time.monotonic() >= deadline:
            _on_timeout()
            return []
        try:
            walked = _walk_matching(self.directory)
        except OSError:
            if self.exit_code != 0:
                walked = {"merged": [], "shards": []}
            else:
                raise
        merged = walked["merged"]
        shards = walked["shards"]
        if self.exit_code != 0:
            paths = [*merged, *shards]
        else:
            non_empty_merged = [p for p in merged if p.is_file() and p.stat().st_size > 0]
            paths = non_empty_merged or shards or merged
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        dedup = self.exit_code != 0 and bool(merged and shards)
        errors_mode = "replace" if self.exit_code != 0 else "strict"
        want = frozenset({"status", "error", "metadata", "responses"})

        if self.exit_code != 0 and deadline is not None and len(paths) > 1:
            # Recover smaller shards first so a single multi-megabyte shard cannot exhaust the abort-recovery
            # budget before complete rows in smaller shards are captured.
            def _shard_size(p: Path) -> tuple[int, str]:
                try:
                    return (p.stat().st_size, str(p))
                except OSError:
                    return (0, str(p))

            paths = sorted(paths, key=_shard_size)

        for idx, path in enumerate(paths):
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                _on_timeout()
                return records
            if self.exit_code != 0 and deadline is not None and len(paths) - idx > 1:
                remaining_shards = len(paths) - idx
                path_deadline: float | None = now + max(0.01, (deadline - now) / remaining_shards)
            else:
                path_deadline = deadline
            try:
                handle = open(path, "rb")
            except OSError:
                if self.exit_code != 0:
                    continue
                raise
            with handle:
                while True:
                    if path_deadline is not None and time.monotonic() >= path_deadline:
                        if deadline is not None and time.monotonic() >= deadline:
                            _on_timeout()
                            return records
                        break
                    line_start = handle.tell()
                    probe = handle.readline(_STREAM_LINE_THRESHOLD + 1)
                    if not probe:
                        break
                    if len(probe) <= _STREAM_LINE_THRESHOLD:
                        stripped = probe.strip()
                        if not stripped:
                            continue
                        try:
                            item = json.loads(stripped.decode("utf-8", errors=errors_mode))
                        except ValueError:
                            if self.exit_code != 0:
                                continue
                            raise
                        if not isinstance(item, dict):
                            continue
                        if phase is not None and (item.get("metadata") or {}).get("benchmark_phase") != phase:
                            continue
                        if dedup:
                            key = _raw_record_key(item)
                            if key in seen:
                                continue
                            seen.add(key)
                        records.append(item)
                        continue
                    fields, next_off, _, timed_out, _, payload_span, _ = _stream_extract_object_fields(
                        handle, line_start, want_fields=want, deadline=path_deadline,
                        compute_line_hash=False, track_payload_span=True, validate_json=True,
                    )
                    if timed_out:
                        if deadline is not None and time.monotonic() >= deadline:
                            _on_timeout()
                            return records
                        break
                    if next_off == line_start:
                        break
                    handle.seek(next_off)
                    if fields is None:
                        continue
                    meta = fields.get("metadata") if isinstance(fields.get("metadata"), Mapping) else {}
                    if phase is not None and meta.get("benchmark_phase") != phase:
                        continue
                    if dedup:
                        line_sha = ""
                        if not _meta_has_identity(meta):
                            digest, hash_to = _hash_file_span(handle, line_start, next_off, deadline=deadline)
                            if hash_to:
                                _on_timeout()
                                return records
                            line_sha = digest or ""
                            handle.seek(next_off)
                        key = _raw_record_key_from_meta(meta, line_sha)
                        if key in seen:
                            continue
                        seen.add(key)
                    req_sha: str | None = None
                    sha_timed_out = False
                    small_payload: dict[str, Any] = {}
                    if payload_span is not None:
                        req_sha, sha_timed_out, small_payload = _canonical_sha_of_json_span(
                            handle, payload_span[0], payload_span[1], deadline=deadline,
                        )
                        handle.seek(next_off)
                    if sha_timed_out:
                        _on_timeout()
                        return records
                    if req_sha is not None:
                        fields["payload"] = small_payload
                        fields["_request_sha"] = req_sha
                        records.append(fields)
                    else:
                        if deadline is not None and time.monotonic() >= deadline:
                            _on_timeout()
                            return records
                        line_len = next_off - line_start
                        if deadline is not None and line_len > _STREAM_MAX_FIELD_BYTES * 2:
                            # Never risk unbounded full-line parsing under a deadline; mark payload overflow explicitly.
                            ov = set(fields.get("_overflow_fields") or ())
                            ov.add("payload")
                            fields["_overflow_fields"] = sorted(ov)
                            fields["payload"] = small_payload
                            records.append(fields)
                            continue
                        handle.seek(line_start)
                        full_line = handle.read(line_len)
                        try:
                            item = json.loads(full_line.strip().decode("utf-8", errors=errors_mode))
                        except ValueError:
                            if self.exit_code != 0:
                                continue
                            raise
                        if isinstance(item, dict):
                            records.append(item)
        if deadline is not None and time.monotonic() >= deadline:
            _on_timeout()
        return records

    def metric_records(self, phase: str | None = "profiling") -> list[dict[str, Any]]:
        records = []
        for path in sorted(self.directory.glob("**/profile_export.jsonl")):
            for line in path.read_text().split("\n"):
                if line.strip():
                    item = json.loads(line)
                    if phase is None or item["metadata"].get("benchmark_phase") == phase:
                        records.append(item)
        return records

    def accuracy_records(self) -> list[dict[str, Any]]:
        path = self.directory / "accuracy_export.aligned.jsonl"
        if not path.is_file():
            path = self.directory / "accuracy_export.jsonl"
        if not path.is_file():
            return []
        return [item for item in map(json.loads, filter(str.strip, path.read_text().split("\n")))
                if item.get("benchmark_phase") == "profiling"]

    def conversation_indices(self, *, deadline: float | None = None, strict_deadline: bool = False) -> dict[str, int]:
        """The dataset's identities in input order, independent of phase credits."""
        path = self.directory / "inputs.json"
        if path.is_file():
            try:
                st = path.stat()
            except OSError:
                if self.exit_code != 0:
                    return {}
                raise
            if st.st_size > 262144 or (deadline is not None and st.st_size > 16384):
                try:
                    with open(path, "rb") as handle:
                        indices, timed_out = _stream_inputs_session_ids(
                            handle, exit_code=self.exit_code, deadline=deadline,
                        )
                    if timed_out:
                        if strict_deadline:
                            raise TimeoutError("reading inputs.json exceeded run deadline")
                        return indices
                    return indices
                except (OSError, ValueError):
                    if self.exit_code != 0:
                        return {}
                    raise
        data = self.json("inputs.json", deadline=deadline, strict_deadline=strict_deadline).get("data", [])
        if not isinstance(data, list):
            return {}
        indices = {}
        for index, item in enumerate(data):
            if deadline is not None and (index & 255) == 0 and time.monotonic() >= deadline:
                if strict_deadline:
                    raise TimeoutError("reading inputs.json exceeded run deadline")
                return indices
            if isinstance(item, Mapping) and "session_id" in item:
                indices[execution.normalize_sample_id(item["session_id"])] = index
            elif self.exit_code == 0:
                raise KeyError("session_id")
        if self.exit_code == 0 and len(indices) != len(data):
            raise ValueError("AIPerf inputs contain duplicate conversation IDs")
        return indices


def _stream_inputs_session_ids(
    handle: Any,
    *,
    exit_code: int,
    deadline: float | None = None,
) -> tuple[dict[str, int], bool]:
    """Single-pass streaming extractor for ``{"data": [{"session_id": ...}, ...]}`` in ``inputs.json``.
    Reads every byte at most once in 32 KiB chunks, hashes >16 KiB ``session_id`` strings on the fly
    into ``__sha256__:<digest>`` without multi-megabyte allocations, and enforces ``deadline`` inside
    inner loops."""
    threshold = execution._LONG_ID_HASH_THRESHOLD
    chunk_sz = 32768 if deadline is not None else _STREAM_CHUNK_BYTES
    indices: dict[str, int] = {}
    item_count = 0

    state = "START"
    depth = 0  # 1=root obj, 2=data array, 3=item obj, >=4=nested inside skipped values
    in_string = False
    escaped = False
    key_buf = bytearray()
    current_key = ""
    skip_return = ""
    skip_base_depth = 0
    item_has_sid = False
    sid_buf = bytearray()
    sid_hasher: Any = None
    sid_parts: list[str] = []
    sid_char_len = 0
    sid_over = False
    sid_carry = b""

    def _feed_sid_raw(raw_bytes: bytes, *, final: bool = False) -> bool:
        nonlocal sid_carry, sid_char_len, sid_over
        seg = sid_carry + raw_bytes
        if not seg:
            return True
        if not final:
            cut = _safe_json_string_split(seg)
            if cut == 0:
                if len(seg) > 64:
                    return False
                sid_carry = seg
                return True
            piece, sid_carry = seg[:cut], seg[cut:]
        else:
            piece, sid_carry = seg, b""
        if b"\\" not in piece and piece.isascii():
            utf8_bytes = piece
            text = piece.decode("ascii")
        else:
            try:
                text = json.loads(b'"' + piece + b'"')
            except ValueError:
                return False
            utf8_bytes = text.encode("utf-8", errors="surrogatepass")
        sid_hasher.update(utf8_bytes)
        if not sid_over:
            sid_char_len += len(text)
            if sid_char_len > threshold:
                sid_over = True
                sid_parts.clear()
            else:
                sid_parts.append(text)
        return True

    steps = 0
    handle.seek(0)
    while state not in ("DONE", "BAD"):
        if deadline is not None and time.monotonic() >= deadline:
            return indices, True
        chunk = handle.read(chunk_sz)
        if not chunk:
            break
        n = len(chunk)
        i = 0
        while i < n and state not in ("DONE", "BAD"):
            steps += 1
            if deadline is not None and (steps & 255) == 0 and time.monotonic() >= deadline:
                return indices, True
            if state == "START":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 123:
                    depth = 1
                    state = "ROOT_KEY"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ROOT_KEY":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 125:
                    state = "DONE"
                    i += 1
                elif ch == 34:
                    key_buf = bytearray()
                    escaped = False
                    state = "ROOT_IN_KEY"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ROOT_IN_KEY":
                sk = i
                i, still_in, escaped = _scan_json_string_end(chunk, i, escaped)
                if len(key_buf) < 256:
                    key_buf.extend(chunk[sk:(i - 1 if not still_in else i)])
                if not still_in:
                    try:
                        current_key = json.loads(b'"' + bytes(key_buf) + b'"')
                    except ValueError:
                        current_key = ""
                    state = "ROOT_COLON"
            elif state == "ROOT_COLON":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 58:
                    state = "ROOT_VAL"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ROOT_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if current_key == "data" and chunk[i] == 91:
                    depth = 2
                    state = "DATA_ITEM"
                    i += 1
                else:
                    in_string = False
                    escaped = False
                    skip_base_depth = 1
                    skip_return = "ROOT_AFTER_VAL"
                    state = "SKIP_VAL"
            elif state == "ROOT_AFTER_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 44:
                    state = "ROOT_KEY"
                    i += 1
                elif ch == 125:
                    state = "DONE"
                    i += 1
                else:
                    state = "BAD"
            elif state == "DATA_ITEM":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 93:
                    depth = 1
                    state = "ROOT_AFTER_VAL"
                    i += 1
                elif ch == 123:
                    depth = 3
                    item_has_sid = False
                    state = "ITEM_KEY"
                    i += 1
                else:
                    # Non-object element inside data array
                    item_count += 1
                    if exit_code == 0:
                        raise KeyError("session_id")
                    in_string = False
                    escaped = False
                    skip_base_depth = 2
                    skip_return = "DATA_AFTER_ITEM"
                    state = "SKIP_VAL"
            elif state == "DATA_AFTER_ITEM":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 44:
                    state = "DATA_ITEM"
                    i += 1
                elif ch == 93:
                    depth = 1
                    state = "ROOT_AFTER_VAL"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ITEM_KEY":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 125:
                    if not item_has_sid and exit_code == 0:
                        raise KeyError("session_id")
                    item_count += 1
                    depth = 2
                    state = "DATA_AFTER_ITEM"
                    i += 1
                elif ch == 34:
                    key_buf = bytearray()
                    escaped = False
                    state = "ITEM_IN_KEY"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ITEM_IN_KEY":
                sk = i
                i, still_in, escaped = _scan_json_string_end(chunk, i, escaped)
                if len(key_buf) < 256:
                    key_buf.extend(chunk[sk:(i - 1 if not still_in else i)])
                if not still_in:
                    try:
                        current_key = json.loads(b'"' + bytes(key_buf) + b'"')
                    except ValueError:
                        current_key = ""
                    state = "ITEM_COLON"
            elif state == "ITEM_COLON":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if chunk[i] == 58:
                    state = "ITEM_VAL"
                    i += 1
                else:
                    state = "BAD"
            elif state == "ITEM_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                if current_key == "session_id":
                    if chunk[i] == 34:
                        sid_hasher = hashlib.sha256()
                        sid_parts = []
                        sid_char_len = 0
                        sid_over = False
                        sid_carry = b""
                        in_string = True
                        escaped = False
                        state = "IN_SID_STR"
                        i += 1
                    else:
                        sid_buf = bytearray()
                        state = "IN_SID_SCALAR"
                else:
                    in_string = False
                    escaped = False
                    skip_base_depth = 3
                    skip_return = "ITEM_AFTER_VAL"
                    state = "SKIP_VAL"
            elif state == "IN_SID_STR":
                ss = i
                i, in_string, escaped = _scan_json_string_end(chunk, i, escaped)
                raw_part = chunk[ss:(i - 1 if not in_string else i)]
                if not _feed_sid_raw(raw_part, final=not in_string):
                    state = "BAD"
                    break
                if not in_string:
                    sid_val = (execution.NormalizedSampleId(f"{execution._HASH_ID_PREFIX}{sid_hasher.hexdigest()}") if sid_over
                               else execution.normalize_sample_id("".join(sid_parts)))
                    indices[sid_val] = item_count
                    item_has_sid = True
                    state = "ITEM_AFTER_VAL"
            elif state == "IN_SID_SCALAR":
                ch = chunk[i]
                if ch in (44, 125):
                    try:
                        val = json.loads(bytes(sid_buf).strip().decode("utf-8", errors="replace"))
                    except ValueError:
                        state = "BAD"
                        break
                    indices[execution.normalize_sample_id(val)] = item_count
                    item_has_sid = True
                    state = "ITEM_AFTER_VAL"
                else:
                    if len(sid_buf) < 4096:
                        sid_buf.append(ch)
                    i += 1
            elif state == "ITEM_AFTER_VAL":
                i = _skip_ws_in_chunk(chunk, i)
                if i >= n:
                    break
                ch = chunk[i]
                if ch == 44:
                    state = "ITEM_KEY"
                    i += 1
                elif ch == 125:
                    if not item_has_sid and exit_code == 0:
                        raise KeyError("session_id")
                    item_count += 1
                    depth = 2
                    state = "DATA_AFTER_ITEM"
                    i += 1
                else:
                    state = "BAD"
            elif state == "SKIP_VAL":
                if in_string:
                    i, in_string, escaped = _scan_json_string_end(chunk, i, escaped)
                    continue
                ch = chunk[i]
                if ch == 34:
                    in_string = True
                    escaped = False
                    i += 1
                elif ch in (123, 91):
                    depth += 1
                    i += 1
                elif ch in (125, 93):
                    if depth == skip_base_depth:
                        state = skip_return
                    else:
                        depth -= 1
                        if depth < skip_base_depth:
                            state = "BAD"
                            break
                        i += 1
                elif ch == 44 and depth == skip_base_depth:
                    state = skip_return
                else:
                    m = (_STRUCT_WITH_COMMA_RE if depth == skip_base_depth else _STRUCT_NO_COMMA_RE).search(chunk, i + 1)
                    i = m.start() if m is not None else n

    if deadline is not None and time.monotonic() >= deadline:
        return indices, True
    if state == "BAD":
        raise ValueError("malformed inputs.json")
    if exit_code == 0 and len(indices) != item_count:
        raise ValueError("AIPerf inputs contain duplicate conversation IDs")
    return indices, False


def _raw_record_key(item: Mapping[str, Any]) -> str:
    meta = item.get("metadata") or {}
    if meta.get("x_request_id"):
        return f"xid:{execution.normalize_sample_id(meta['x_request_id'])}"
    if meta.get("conversation_id") is not None:
        cid = execution.normalize_sample_id(meta["conversation_id"])
        return f"cid:{cid}:{meta.get('session_num')}:{meta.get('turn_index')}:{meta.get('benchmark_phase')}"
    return f"sha:{execution._canonical_json_sha256(item)}"


def _check_fail_fast(fail_fast: Callable[..., str | None], remaining_s: float, *,
                     final: bool = False, deadline: float | None = None) -> str | None:
    if remaining_s <= 0:
        if final:
            raise TimeoutError("final fail-fast verification timed out")
        return None
    call: Callable[[], str | None] = fail_fast
    if final or deadline is not None:
        try:
            params = inspect.signature(fail_fast).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs: dict[str, Any] = {}
            if accepts_var_kw or "final" in params:
                kwargs["final"] = final
            if accepts_var_kw or "deadline" in params:
                kwargs["deadline"] = deadline
            if kwargs:
                def call():
                    return fail_fast(**kwargs)
        except (TypeError, ValueError):
            pass
    return cancel.wait_for(call, timeout_s=remaining_s)


def _snapshot_clients_checked(proc_info: Mapping[str, Any], *, full_scan: bool = False) -> tuple[list[int], bool]:
    """Snapshot the client's process tree and return ``(living_pids, verified)``.
    Separates ``/proc`` probe failures (such as ``EIO`` on ``/proc/<pid>/task``) from an empty tree,
    verifying with the per-attempt subreaper when available."""
    from . import services

    pid = proc_info.get("pid")
    marker = proc_info.get("marker")
    root_start = proc_info.get("root_start")
    min_start = proc_info.get("min_start")
    process = proc_info.get("process")
    reaper_pid = proc_info.get("reaper_pid")
    tree = proc_info.get("tree")
    if root_start is None and process is not None and process.poll() is None:
        root_start = services._pid_starttime(process.pid)
        if root_start is not None and isinstance(proc_info, dict):
            proc_info["root_start"] = root_start
            if isinstance(tree, dict):
                tree.setdefault(process.pid, root_start)
    if full_scan:
        fresh, ok, _ = services._process_tree_checked(
            pid or 0, marker=marker, root_start=root_start,
            known_starts=tree if isinstance(tree, dict) else None,
            min_start=min_start, reaper_pid=reaper_pid, process=process,
        )
        if isinstance(tree, dict):
            services._merge_tree(tree, fresh)
            living = []
            for p, s in tree.items():
                pst, pok = services._pid_starttime_checked(p)
                if not pok:
                    ok = False
                    living.append(p)
                elif pst == s or p in fresh:
                    living.append(p)
        else:
            living = list(fresh.keys())
    else:
        roots: list[int] = []
        stat_ok = True
        if isinstance(tree, dict):
            for p, s in tree.items():
                pst, pok = services._pid_starttime_checked(p)
                if not pok:
                    stat_ok = False
                    roots.append(p)
                elif pst == s:
                    roots.append(p)
        if pid is not None:
            pid_st, pid_ok = services._pid_starttime_checked(pid)
            if not pid_ok:
                stat_ok = False
            if (root_start is not None and pid_st == root_start) or not pid_ok or (process is not None and process.poll() is None):
                roots.append(pid)
        if reaper_pid is not None:
            roots.append(reaper_pid)
        fresh, fast_ok = services._descendants_fast_checked(roots, known_starts=tree if isinstance(tree, dict) else None)
        ok = fast_ok and stat_ok
        if reaper_pid is not None:
            fresh.pop(reaper_pid, None)
        if isinstance(tree, dict):
            services._merge_tree(tree, fresh)
            living = []
            for p, s in tree.items():
                pst, pok = services._pid_starttime_checked(p)
                if not pok:
                    ok = False
                    living.append(p)
                elif pst == s or p in fresh:
                    living.append(p)
        else:
            living = list(fresh.keys())
        # Whenever /proc scanning failed or appears empty on a supervised process, verify with the subreaper.
        sub_fn = getattr(process, "subreaper_descendants", None)
        if callable(sub_fn) and reaper_pid is not None and (not ok or not living):
            sub_desc = sub_fn()
            if sub_desc is None:
                ok = False
            else:
                me = os.getpid()
                filtered = {p: s for p, s in sub_desc.items()
                            if p != me and p != reaper_pid
                            and not (isinstance(tree, dict) and p in tree and tree[p] != s)}
                if isinstance(tree, dict):
                    services._merge_tree(tree, filtered)
                for p in filtered:
                    if p not in living:
                        living.append(p)
                # Only treat subreaper verification as authoritative if subreaper confirmed no unread /proc entries.
                ok = True
    if process is not None and process.poll() is None and process.pid not in living:
        living.append(process.pid)
    return living, ok


def _snapshot_clients(proc_info: Mapping[str, Any], *, full_scan: bool = False) -> list[int]:
    living, _ = _snapshot_clients_checked(proc_info, full_scan=full_scan)
    return living


def _reap_client_tree_body(pid: int | None, *, marker: str, root_start: str | None,
                           process: subprocess.Popen | None = None,
                           tracked_tree: dict[int, str] | None = None,
                           min_start: int | None = None,
                           reaper_pid: int | None = None,
                           on_verified: Callable[[], None] | None = None) -> None:
    from . import services

    if reaper_pid is None and process is not None:
        reaper_pid = getattr(process, "reaper_pid", None)
    if root_start is None and process is not None:
        root_start = getattr(process, "root_start", None)
    if root_start is None and process is not None and process.poll() is None:
        root_start = services._pid_starttime(process.pid)
    tree: dict[int, str] = dict(tracked_tree) if tracked_tree is not None else {}
    # Snapshot descendants BEFORE killing the leader (~0.1 ms) so env-stripped children are captured while linked.
    roots = [p for p, s in tree.items() if services._pid_starttime(p) == s]
    if pid is not None and ((root_start is not None and services._pid_starttime(pid) == root_start)
                            or (process is not None and process.poll() is None)):
        roots.append(pid)
    if reaper_pid is not None:
        roots.append(reaper_pid)
    fast = services._descendants_fast(roots, known_starts=tree)
    if reaper_pid is not None:
        fast.pop(reaper_pid, None)
    services._merge_tree(tree, fast)
    if root_start is not None and pid is not None and services._pid_starttime(pid) == root_start:
        tree.setdefault(pid, root_start)
    unreaped_root = process is not None and process.poll() is None
    if pid is not None and ((root_start is not None and services._pid_starttime(pid) == root_start) or unreaped_root):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if process is not None and process.poll() is None:
        try:
            process.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
        services._bounded_wait(process, min(services.FORCE_STOP_S, 1.0))
    need_final_scan = False
    scan_ok = True
    scan_err: str | None = None
    last_fresh: dict[int, str] = {}
    for _ in range(3):
        fresh, ok, err = services._process_tree_checked(
            pid or 0, marker=marker, root_start=root_start,
            known_starts=tree, min_start=min_start,
            reaper_pid=reaper_pid, process=process,
        )
        scan_ok, scan_err, last_fresh = ok, err, fresh
        services._merge_tree(tree, fresh)
        living = {p: s for p, s in tree.items() if services._pid_starttime(p) == s or p in fresh}
        if not living and (process is None or process.poll() is not None) and ok:
            need_final_scan = False
            break
        need_final_scan = True
        attempted, succeeded = services._signal_tree(pid or 0, living, signal.SIGKILL,
                                                     root_start=root_start, process=process)
        if err is not None and os.kill is services._REAL_OS_KILL and os.killpg is services._REAL_OS_KILLPG:
            sub_kill = getattr(process, "subreaper_kill", None)
            if callable(sub_kill) and sub_kill(signal.SIGKILL) is not None:
                attempted = True
                succeeded = True
        wait_s = services.FORCE_STOP_S if (succeeded or not attempted) else min(services.FORCE_STOP_S, 0.05)
        if process is not None and process.poll() is None:
            services._bounded_wait(process, wait_s)
        services._wait_tree_exit(living, wait_s)
        if attempted and not succeeded:
            break
    if tracked_tree is not None:
        services._merge_tree(tracked_tree, tree)
    if need_final_scan:
        fresh, ok, err = services._process_tree_checked(
            pid or 0, marker=marker, root_start=root_start,
            known_starts=tree, min_start=min_start,
            reaper_pid=reaper_pid, process=process,
        )
        scan_ok, scan_err, last_fresh = ok, err, fresh
        services._merge_tree(tree, fresh)
    remaining = sorted(p for p, s in tree.items() if services._pid_starttime(p) == s or p in last_fresh)
    if process is not None and process.poll() is None and process.pid not in remaining:
        remaining.append(process.pid)
    if remaining:
        raise services.GpuStateError(
            f"failed to stop AIPerf client process(es) {sorted(remaining)} (pid {pid}); refusing to continue"
        )
    if not scan_ok:
        raise services.GpuStateError(
            f"cannot verify AIPerf client process cleanup (pid {pid}, /proc scan failed: {scan_err}); refusing to continue"
        )
    if on_verified is not None:
        on_verified()


def _reap_client_tree_guarded(pid: int | None, *, marker: str, root_start: str | None,
                              process: subprocess.Popen | None = None,
                              tracked_tree: dict[int, str] | None = None,
                              min_start: int | None = None,
                              reaper_pid: int | None = None,
                              on_verified: Callable[[], None] | None = None,
                              reaped: dict[str, bool]) -> tuple[BaseException | None, bool]:
    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint: Any = None
    sigint_deferred = False
    deferred_interrupt: BaseException | None = None

    def _defer_sigint(_signum: int, _frame: Any) -> None:
        nonlocal sigint_deferred
        sigint_deferred = True

    def _install_sigint() -> None:
        nonlocal prev_sigint
        if not in_main_thread or prev_sigint is not None:
            return
        try:
            prev_sigint = signal.signal(signal.SIGINT, _defer_sigint)
        except (ValueError, OSError):
            prev_sigint = None

    def _mark_done() -> None:
        reaped["done"] = True
        if on_verified is not None:
            on_verified()

    try:
        try:
            _install_sigint()
            if not reaped["done"]:
                _reap_client_tree_body(
                    pid, marker=marker, root_start=root_start, process=process,
                    tracked_tree=tracked_tree, min_start=min_start, reaper_pid=reaper_pid,
                    on_verified=_mark_done,
                )
        except KeyboardInterrupt as exc:
            deferred_interrupt = exc
            try:
                _install_sigint()
            except KeyboardInterrupt:
                pass
            if not reaped["done"]:
                _reap_client_tree_body(
                    pid, marker=marker, root_start=root_start, process=process,
                    tracked_tree=tracked_tree, min_start=min_start, reaper_pid=reaper_pid,
                    on_verified=_mark_done,
                )
    finally:
        try:
            if not reaped["closed"]:
                close_reaper = getattr(process, "close_reaper", None)
                if callable(close_reaper):
                    reaped["closed"] = True
                    close_reaper(wait_s=0.5 if (process is None or process.poll() is not None) else 0.0)
        finally:
            if in_main_thread and prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass
    return deferred_interrupt, sigint_deferred


def _reap_client_tree(pid: int | None, *, marker: str, root_start: str | None,
                      process: subprocess.Popen | None = None,
                      tracked_tree: dict[int, str] | None = None,
                      min_start: int | None = None,
                      reaper_pid: int | None = None,
                      on_verified: Callable[[], None] | None = None) -> None:
    try:
        reaped = {"done": False, "closed": False}
        deferred_interrupt, sigint_deferred = _reap_client_tree_guarded(
            pid, marker=marker, root_start=root_start, process=process,
            tracked_tree=tracked_tree, min_start=min_start, reaper_pid=reaper_pid,
            on_verified=on_verified, reaped=reaped,
        )
    except BaseException:
        state = locals().get("reaped")
        if not isinstance(state, dict):
            state = {"done": False, "closed": False}
        if not state.get("done") or not state.get("closed"):
            _reap_client_tree_guarded(
                pid, marker=marker, root_start=root_start, process=process,
                tracked_tree=tracked_tree, min_start=min_start, reaper_pid=reaper_pid,
                on_verified=on_verified, reaped=state,
            )
        raise
    if deferred_interrupt is not None:
        raise deferred_interrupt
    if sigint_deferred:
        raise KeyboardInterrupt()


def _run(command: Sequence[str], log: Any, env: Mapping[str, str], timeout_s: float, *, cwd: Path | None = None,
         fail_fast: Callable[[], str | None] | None = None, poll_interval_s: float = 1.0,
         marker: str | None = None, cleanup_on_exit: bool = True,
         proc_info: dict[str, Any] | None = None, deadline: float | None = None) -> int:
    """AIPerf in a process group of its own under a per-attempt subreaper, stopped at its deadline
    (TimeoutExpired), when the run is cancelled (``cancel.Cancelled``), when ``fail_fast`` reports an abort
    reason (``FailFastError``), or on any interrupt of this thread."""
    from . import services

    run_env = dict(env)
    marker = marker or run_env.get(services.SERVER_INSTANCE_ENV) or uuid.uuid4().hex
    run_env[services.SERVER_INSTANCE_ENV] = marker
    deadline = (time.monotonic() + timeout_s) if deadline is None else deadline
    min_start = services._boot_jiffies()
    hard_s = max(0.0, deadline - time.monotonic())
    proc_owner: list[Any] = []
    process: Any = None
    tracked_tree: dict[int, str] = {}
    reaper_pid: int | None = None
    local_info: dict[str, Any] = {
        "pid": None, "root_start": None, "marker": marker,
        "min_start": min_start, "tree": tracked_tree, "process": None,
        "reaper_pid": None, "reaped": False,
    }
    aborted = False
    try:
        try:
            spawn_params = inspect.signature(services._spawn_supervised).parameters
            spawn_kw: dict[str, Any] = {
                "stdout": log, "stderr": subprocess.STDOUT, "env": run_env,
                "cwd": cwd, "hard_timeout_s": hard_s, "deadline": deadline,
            }
            if "owner" in spawn_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in spawn_params.values()):
                spawn_kw["owner"] = proc_owner
            process = services._spawn_supervised(list(command), **spawn_kw)
            root_start = getattr(process, "root_start", None) or services._pid_starttime(process.pid)
            reaper_pid = getattr(process, "reaper_pid", None)
            if root_start is not None:
                tracked_tree[process.pid] = root_start
            local_info.update({
                "pid": process.pid, "root_start": root_start, "process": process, "reaper_pid": reaper_pid,
            })
            if proc_info is not None:
                proc_info.update(local_info)
                local_info = proc_info
            _snapshot_clients(local_info)
            interval = max(0.05, float(poll_interval_s))
            step = max(0.05, min(1.0, interval)) if fail_fast is not None else 0.2
            next_check = time.monotonic() + min(interval, max(0.05, timeout_s / 2.0))
            fast_polls = 5
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(list(command), timeout_s)
                wait_step = min(0.02, step, remaining) if fast_polls > 0 else min(step, remaining)
                if fast_polls > 0:
                    fast_polls -= 1
                try:
                    code = process.wait(timeout=wait_step)
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(list(command), timeout_s)
                    _snapshot_clients(local_info, full_scan=(local_info.get("reaper_pid") is None))
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(list(command), timeout_s)
                    if cleanup_on_exit and fail_fast is not None:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise subprocess.TimeoutExpired(list(command), timeout_s)
                        try:
                            if reason := _check_fail_fast(fail_fast, left, final=True, deadline=deadline):
                                raise FailFastError(reason) from None
                        except TimeoutError:
                            raise subprocess.TimeoutExpired(list(command), timeout_s) from None
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(list(command), timeout_s)
                    return code
                except subprocess.TimeoutExpired:
                    cancel.check()
                    _snapshot_clients(local_info)
                    now = time.monotonic()
                    if now >= deadline:
                        raise subprocess.TimeoutExpired(list(command), timeout_s) from None
                    if fail_fast is not None and now >= next_check:
                        next_check = now + interval
                        try:
                            reason = _check_fail_fast(fail_fast, deadline - now)
                        except TimeoutError:
                            raise subprocess.TimeoutExpired(list(command), timeout_s) from None
                        if reason:
                            raise FailFastError(reason) from None
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(list(command), timeout_s) from None
        except BaseException:
            aborted = True
            if process is None and proc_owner:
                process = proc_owner[0]
                reaper_pid = getattr(process, "reaper_pid", None)
                if local_info.get("root_start") is None:
                    local_info["root_start"] = getattr(process, "root_start", None) or services._pid_starttime(process.pid)
            if process is not None and not local_info.get("reaped"):
                _reap_client_tree(process.pid, marker=marker, root_start=local_info.get("root_start"),
                                  process=process, tracked_tree=tracked_tree, min_start=min_start,
                                  reaper_pid=reaper_pid,
                                  on_verified=lambda: local_info.__setitem__("reaped", True))
            raise
        finally:
            if cleanup_on_exit and not aborted and not local_info.get("reaped") and process is not None:
                _reap_client_tree(process.pid, marker=marker, root_start=local_info.get("root_start"),
                                  process=process, tracked_tree=tracked_tree, min_start=min_start,
                                  reaper_pid=reaper_pid,
                                  on_verified=lambda: local_info.__setitem__("reaped", True))
    finally:
        # Outer safety net: if a real SIGINT hit before _reap_client_tree installed its SIGINT guard,
        # guarantee the supervised client and its subreaper are still reaped.
        if (aborted or cleanup_on_exit) and not local_info.get("reaped"):
            if process is None and proc_owner:
                process = proc_owner[0]
                reaper_pid = getattr(process, "reaper_pid", None)
                if local_info.get("root_start") is None:
                    local_info["root_start"] = getattr(process, "root_start", None) or services._pid_starttime(process.pid)
            if process is not None:
                _reap_client_tree(process.pid, marker=marker, root_start=local_info.get("root_start"),
                                  process=process, tracked_tree=tracked_tree, min_start=min_start,
                                  reaper_pid=reaper_pid,
                                  on_verified=lambda: local_info.__setitem__("reaped", True))


def _invoke_run(command: Sequence[str], log: Any, env: Mapping[str, str], timeout_s: float, *,
                fail_fast: Callable[[], str | None] | None = None, poll_interval_s: float = 1.0,
                marker: str | None = None, cleanup_on_exit: bool = True,
                proc_info: dict[str, Any] | None = None, deadline: float | None = None) -> int:
    """Call ``_run`` while staying compatible with test doubles that omit newer keyword parameters."""
    params = inspect.signature(_run).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    extra: dict[str, Any] = {}
    if fail_fast is not None:
        extra["fail_fast"] = fail_fast
        extra["poll_interval_s"] = poll_interval_s
    for key, value in (("marker", marker), ("cleanup_on_exit", cleanup_on_exit),
                       ("proc_info", proc_info), ("deadline", deadline)):
        if accepts_var_kw or key in params:
            extra[key] = value
    return _run(command, log, env, timeout_s, **extra)


def _reap_once(proc_info: dict[str, Any], marker: str) -> None:
    if proc_info.get("reaped") or proc_info.get("pid") is None:
        return
    t0 = time.monotonic()
    verified = False

    def _mark_verified() -> None:
        nonlocal verified
        verified = True

    try:
        try:
            _reap_client_tree(proc_info.get("pid"), marker=marker, root_start=proc_info.get("root_start"),
                              process=proc_info.get("process"), tracked_tree=proc_info.get("tree"),
                              min_start=proc_info.get("min_start"), reaper_pid=proc_info.get("reaper_pid"),
                              on_verified=_mark_verified)
        finally:
            proc_info["reap_elapsed_s"] = round(time.monotonic() - t0, 4)
            if verified:
                proc_info["reaped"] = True
    finally:
        if not proc_info.get("reaped") and proc_info.get("pid") is not None:
            _reap_client_tree(proc_info.get("pid"), marker=marker, root_start=proc_info.get("root_start"),
                              process=proc_info.get("process"), tracked_tree=proc_info.get("tree"),
                              min_start=proc_info.get("min_start"), reaper_pid=proc_info.get("reaper_pid"),
                              on_verified=_mark_verified)
            proc_info["reap_elapsed_s"] = round(time.monotonic() - t0, 4)
            if verified:
                proc_info["reaped"] = True


def _invoke_record(run: AiperfRun, evidence: Mapping[str, Any] | None, *,
                   deadline: float | None = None, strict_deadline: bool = False) -> None:
    params = inspect.signature(execution.record).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    extra: dict[str, Any] = {}
    if accepts_var_kw or "deadline" in params:
        extra["deadline"] = deadline
    if accepts_var_kw or "strict_deadline" in params:
        extra["strict_deadline"] = strict_deadline
    execution.record(run, evidence, **extra)


def run_aiperf(environment: Environment, out: Path, arguments: Sequence[str], *,
               env: Mapping[str, str] | None = None, timeout_s: float = 7200,
               model_name: str = "trtmc", command_prefix: Sequence[str] | None = None,
               request_timeout_s: float = 1800,
               fail_fast: Callable[[], str | None] | None = None,
               poll_interval_s: float = 1.0) -> AiperfRun:
    from . import services

    arguments, evidence = execution.prepare(arguments)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    command = [*(command_prefix or [str(environment["aiperf"])]), "profile", "--model", model_name, "--ui-type", "none",
               "--export-level", "raw", "--artifact-dir", str(out), "--random-seed", "0",
               "--request-timeout-seconds", str(request_timeout_s), *arguments]
    # Tokenizers and public datasets load online (AIPerf's offline path rejects local tokenizer
    # directories); keep the datasets cache private to this environment.
    client_env = {key: value for key, value in os.environ.items()
                  if key not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    client_env["HF_DATASETS_CACHE"] = str(environment["hf_datasets_cache"])
    client_env.update(env or {})
    marker = uuid.uuid4().hex
    client_env[services.SERVER_INSTANCE_ENV] = marker
    proc_info: dict[str, Any] = {}
    services._write_regular_text(out.parent / f"{out.name}.command.json", json.dumps(command))
    started = time.monotonic()
    deadline = started + timeout_s
    record_committed = False
    try:
        try:
            with services._open_regular_file(out.parent / f"{out.name}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "w") as log:
                code = _invoke_run(command, log, client_env, timeout_s, fail_fast=fail_fast,
                                   poll_interval_s=poll_interval_s, marker=marker,
                                   cleanup_on_exit=False, proc_info=proc_info, deadline=deadline)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout_s)
            settle_status: dict[str, str] = {}
            wait_limit_s = min(180.0, remaining)
            ready = _invoke_wait_ready(out, timeout_s=wait_limit_s, exit_code=code,
                                       proc_info=proc_info, fail_fast=fail_fast, poll_interval_s=poll_interval_s,
                                       status_out=settle_status)
            cancel.check()
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout_s)
            if code == 0 and ready is False:
                if settle_status.get("reason") == "incomplete_export":
                    raise ExportFinalizationError(
                        f"AIPerf export incomplete: merged raw export did not cover shard records after settle grace ({out})"
                    )
                raise subprocess.TimeoutExpired(command, wait_limit_s)
            if fail_fast is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                try:
                    if reason := _check_fail_fast(fail_fast, remaining, final=True, deadline=deadline):
                        raise FailFastError(reason) from None
                except TimeoutError:
                    raise subprocess.TimeoutExpired(command, timeout_s) from None
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout_s)
            _reap_once(proc_info, marker)
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout_s)
            run = AiperfRun(out, code, command)
            batches_before = execution.committed_batch_count()
            try:
                _invoke_record(run, evidence, deadline=deadline, strict_deadline=True)
                record_committed = True
            except TimeoutError as err:
                batches_after = execution.committed_batch_count()
                record_committed = bool(
                    getattr(err, "committed", False)
                    or (batches_before is not None and batches_after is not None and batches_after > batches_before)
                )
                raise subprocess.TimeoutExpired(command, timeout_s) from None
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout_s)
            cancel.check()
            return run
        except (FailFastError, ExportFinalizationError, subprocess.TimeoutExpired, cancel.Cancelled) as abort_error:
            reap_error: BaseException | None = None
            try:
                _reap_once(proc_info, marker)
            except BaseException as error:  # noqa: BLE001 - preserve GpuStateError while recording partial rows
                reap_error = error
            if not record_committed:
                abort_deadline = time.monotonic() + min(0.25, max(0.03, timeout_s * 0.25))
                try:  # record any already-written raw rows within a tight cap so first_native() supersedes them cleanly
                    _invoke_record(AiperfRun(out, -1, command), evidence, deadline=abort_deadline, strict_deadline=False)
                except Exception:  # noqa: BLE001 - never mask the abort reason
                    pass
            if reap_error is not None:
                raise reap_error from abort_error
            raise
        except BaseException:
            _reap_once(proc_info, marker)
            raise
    finally:
        if proc_info.get("pid") is not None and not proc_info.get("reaped"):
            _reap_once(proc_info, marker)


def _invoke_wait_ready(out: Path, *, timeout_s: float = 180.0, exit_code: int = 0,
                       proc_info: Mapping[str, Any] | None = None,
                       fail_fast: Callable[[], str | None] | None = None,
                       poll_interval_s: float = 1.0,
                       status_out: dict[str, str] | None = None) -> bool | None:
    """Call ``_wait_ready`` while staying compatible with 1-arg test doubles ``lambda out: None``."""
    params = inspect.signature(_wait_ready).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {key: value for key, value in (("timeout_s", timeout_s), ("exit_code", exit_code),
                                            ("proc_info", proc_info), ("fail_fast", fail_fast),
                                            ("poll_interval_s", poll_interval_s),
                                            ("status_out", status_out))
              if accepts_var_kw or key in params}
    return _wait_ready(out, **kwargs)


def _export_sizes(out: Path) -> tuple[int, ...] | None:
    try:
        walked = _walk_matching(out)
        # Track merged, shard, and profile files together so a zero-byte merged placeholder never
        # hides active progress in detached worker shards.
        return tuple(path.stat().st_size for path in [*walked["merged"], *walked["shards"], *walked["profiles"]])
    except OSError:
        return None


def _has_ready_marker(out: Path) -> bool:
    try:
        return bool(_walk_matching(out)["markers"])
    except OSError:
        return False


def _complete_record_counts(paths: Sequence[Path], *, deadline: float | None = None) -> tuple[Counter[str], bool]:
    """Count complete raw JSONL record identities across ``paths`` using the streaming parser.
    Returns ``(counts, verified)`` where ``verified`` is False on any I/O error, malformed/truncated
    record, non-empty file with zero parsed records, or deadline expiry."""
    counts: Counter[str] = Counter()
    want = frozenset({"metadata"})
    for path in paths:
        if deadline is not None and time.monotonic() >= deadline:
            return counts, False
        try:
            st_size = path.stat().st_size
        except OSError:
            return counts, False
        entries, _, reached_eof, ok = iter_jsonl_summaries(
            path, want_fields=want, deadline=deadline, compute_line_hash=False, lazy_line_hash=True,
            strict_malformed=True,
        )
        if not ok or not reached_eof:
            return counts, False
        if st_size > 0 and not entries:
            return counts, False
        for fields, line_sha, _ in entries:
            meta = fields.get("metadata") if isinstance(fields.get("metadata"), Mapping) else {}
            counts[_raw_record_key_from_meta(meta, line_sha or "")] += 1
    return counts, True


def _merged_covers_shards(out: Path, *, deadline: float | None = None) -> bool:
    """True only when every complete shard record (respecting multiplicity and turn identity) is
    positively verified present in the merged raw export. Directory/file I/O errors, malformed/torn
    shards, or timeouts return False."""
    try:
        walked = _walk_matching(out)
        merged = [p for p in walked["merged"] if p.is_file() and p.stat().st_size > 0]
        shards = [p for p in walked["shards"] if p.is_file() and p.stat().st_size > 0]
    except OSError:
        return False
    if not merged or not shards:
        return True
    shard_counts, shard_ok = _complete_record_counts(shards, deadline=deadline)
    if not shard_ok or not shard_counts:
        return False
    merged_counts, merged_ok = _complete_record_counts(merged, deadline=deadline)
    if not merged_ok:
        return False
    return all(merged_counts[key] >= count for key, count in shard_counts.items())


def _wait_ready(out: Path, timeout_s: float = 180, *, exit_code: int = 0,
                proc_info: Mapping[str, Any] | None = None,
                fail_fast: Callable[[], str | None] | None = None,
                poll_interval_s: float = 1.0,
                status_out: dict[str, str] | None = None) -> bool:
    """AIPerf finalizes exports asynchronously after the CLI returns; wait until any detached export
    worker finishes, the ready marker appears, merged exports cover raw shards, and sizes settle."""
    deadline = time.monotonic() + timeout_s
    interval = max(0.05, float(poll_interval_s))
    next_check = time.monotonic() + interval

    def _poll_fail_fast() -> None:
        nonlocal next_check
        if fail_fast is None:
            return
        now = time.monotonic()
        if now < next_check:
            return
        next_check = now + interval
        remaining = deadline - now
        if remaining <= 0:
            return
        try:
            if reason := _check_fail_fast(fail_fast, remaining):
                raise FailFastError(reason) from None
        except TimeoutError:
            pass

    def _has_live_workers(*, full_scan: bool = False) -> bool:
        if not proc_info or proc_info.get("pid") is None:
            return False
        living, verified = _snapshot_clients_checked(proc_info, full_scan=full_scan)
        return bool(living) or not verified

    if exit_code != 0:
        # A CLI failure (for example bad arguments, exit 2) never writes READY_MARKER.
        # Return immediately when no exports exist and no detached workers are live. While detached
        # workers remain alive, give them a bounded grace (strictly inside the caller's deadline) to
        # start writing partial exports, and keep waiting while exports grow or until workers exit,
        # without letting a hung non-writing sleeper turn exit_code!=0 into TimeoutExpired.
        now = time.monotonic()
        rem_now = max(0.0, deadline - now)
        safety_cap = max(now, deadline - min(0.5, rem_now * 0.1))
        idle_grace_s = min(2.5, max(0.15, rem_now * 0.5))
        grace_deadline = min(safety_cap, now + idle_grace_s)
        while time.monotonic() < grace_deadline:
            cancel.check()
            _poll_fail_fast()
            if _has_ready_marker(out) or _export_sizes(out) or not _has_live_workers():
                break
            time.sleep(min(0.05, max(0.01, grace_deadline - time.monotonic())))
        if not _has_ready_marker(out) and not _export_sizes(out):
            return True
        last_sizes = _export_sizes(out)
        last_progress = time.monotonic()
        while time.monotonic() < safety_cap and _has_live_workers():
            cancel.check()
            _poll_fail_fast()
            cur_sizes = _export_sizes(out)
            now = time.monotonic()
            if cur_sizes != last_sizes:
                last_sizes = cur_sizes
                last_progress = now
            elif now - last_progress >= idle_grace_s:
                return True
            time.sleep(min(0.05, max(0.01, safety_cap - now)))
        if _has_live_workers():
            return True
    marker_step = min(0.05, max(0.01, timeout_s / 6.0))
    while time.monotonic() < deadline and ((exit_code == 0 and not _has_ready_marker(out)) or _has_live_workers()):
        cancel.check()
        _poll_fail_fast()
        time.sleep(min(marker_step, max(0.005, deadline - time.monotonic())))
    if exit_code == 0 and (not _has_ready_marker(out) or _has_live_workers()):
        if status_out is not None:
            status_out["reason"] = "wait_timeout"
        return False
    if exit_code != 0 and not _export_sizes(out) and not _has_live_workers():
        return True
    settle_step = min(0.05 if (proc_info or exit_code != 0) else 1.0, max(0.01, timeout_s / 6.0))
    previous = None
    mismatch_since: float | None = None
    mismatch_grace = min(2.0, max(0.25, timeout_s))
    while time.monotonic() < deadline:
        cancel.check()
        _poll_fail_fast()
        if _has_live_workers():
            previous = None
            mismatch_since = None
            time.sleep(min(settle_step, max(0.005, deadline - time.monotonic())))
            continue
        sizes = _export_sizes(out)
        if sizes is None:
            previous = None
            time.sleep(min(settle_step, max(0.005, deadline - time.monotonic())))
            continue
        if sizes and sizes == previous:
            if exit_code != 0 or _merged_covers_shards(out, deadline=deadline):
                if _has_live_workers(full_scan=True):
                    previous = None
                    mismatch_since = None
                    time.sleep(min(settle_step, max(0.005, deadline - time.monotonic())))
                    continue
                return True
            now = time.monotonic()
            if now >= deadline:
                if status_out is not None:
                    status_out["reason"] = "wait_timeout"
                return False
            if mismatch_since is None:
                mismatch_since = now
            elif now - mismatch_since >= mismatch_grace:
                if status_out is not None:
                    status_out["reason"] = "incomplete_export"
                return False
        previous = sizes
        time.sleep(min(settle_step, max(0.005, deadline - time.monotonic())))
    if status_out is not None:
        status_out["reason"] = "wait_timeout"
    return False
