# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a synthetic SentencePiece BPE vocabulary for the GPU-free family test."""

from pathlib import Path
import sys


def varint(value):
    data = bytearray()
    while value > 127:
        data.append(128 | (value & 127))
        value >>= 7
    data.append(value)
    return data


def number(key, value):
    return varint(key << 3) + varint(value)


def field(key, value):
    return varint(key << 3 | 2) + varint(len(value)) + value


if __name__ == "__main__":
    pieces = [(b"<unk>", 2), (b"<s>", 3), (b"</s>", 3)]
    pieces.extend((f"<0x{i:02X}>".encode(), 6) for i in range(256))
    pieces.extend((f"fixture{i}".encode(), 1) for i in range(32000 - len(pieces)))
    data = bytearray()
    for value, kind in pieces:
        data += field(1, field(1, value) + number(3, kind))
    data += field(2, number(3, 2) + number(35, 1))
    data += field(3, field(1, b"identity") + number(3, 0) + number(4, 0) + number(5, 0))
    Path(sys.argv[1]).write_bytes(data)
