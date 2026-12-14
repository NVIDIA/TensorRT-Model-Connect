# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the exact audio and vision tensors from a pinned safetensors index."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


REPO = "thinkingmachines/Inkling"
PIN = "828496eeae4c243ff1a22f7f28ff83694f2f7bc9"


def read_range(shard, first, last):
    import requests

    url = f"https://huggingface.co/{REPO}/resolve/{PIN}/{shard}"
    with requests.get(
        url, headers={"Range": f"bytes={first}-{last}"}, timeout=(15, 135), stream=True
    ) as response:
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        length = response.headers.get("Content-Length", "")
        if (
            response.status_code != 206
            or not content_range.startswith(f"bytes {first}-{last}/")
            or length != str(last - first + 1)
        ):
            raise ValueError(f"unexpected shard response for {shard} at bytes {first}-{last}")
        hashes = [source.headers.get("X-Linked-Etag", "").strip('"') for source in response.history]
        sha = next(
            (candidate for candidate in hashes if re.fullmatch("[0-9a-f]{64}", candidate)), None
        )
        if sha is None:
            raise ValueError(f"missing LFS digest for {shard}")
        return response.content, sha


def fetch(checkpoint, output, *, decoder=False):
    import torch
    from safetensors.torch import save_file

    if checkpoint.name != PIN:
        raise ValueError(f"expected checkpoint directory named {PIN}")
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    if decoder:
        keys = sorted(name for name in index if name.startswith((
            "model.llm.layers.0.attn.", "model.llm.layers.0.attn_norm.",
            "model.llm.layers.0.attn_sconv.", "model.llm.layers.2.mlp.gate.",
        )))
        if len(keys) != 15:
            raise ValueError("unexpected Inkling attention and router tensor inventory")
    else:
        keys = sorted(name for name in index if name.startswith(("model.audio.", "model.visual.")))
        if len(keys) != 10:
            raise ValueError("expected ten Inkling conditioning tensors")

    def read_tensor(key):
        shard = index[key]
        if not re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", shard):
            raise ValueError(f"invalid safetensors shard for {key}")
        offset, shard_sha = read_range(shard, 0, 7)
        count = int.from_bytes(offset, "little")
        if not 0 < count < 10_000_000:
            raise ValueError(f"invalid safetensors header size for {shard}")
        raw_header, header_sha = read_range(shard, 8, 7 + count)
        if shard_sha != header_sha:
            raise ValueError(f"inconsistent shard identity for {shard}")
        tensor = json.loads(raw_header)[key]
        first, last = tensor["data_offsets"]
        if first < 0 or not 0 < last - first < 500_000_000:
            raise ValueError(f"invalid safetensors data range for {key}")
        buffer, data_sha = read_range(shard, 8 + count + first, 7 + count + last)
        if shard_sha != data_sha:
            raise ValueError(f"inconsistent shard identity for {key}")
        array = torch.frombuffer(bytearray(buffer), dtype=dtype[tensor["dtype"]]).reshape(
            tensor["shape"]
        )
        receipt = {
            "tensor": key,
            "shard": shard,
            "upstream_shard_sha256": shard_sha,
            "tensor_sha256": hashlib.sha256(buffer).hexdigest(),
            "byte_range": [8 + count + first, 7 + count + last],
            "dtype": tensor["dtype"],
            "shape": tensor["shape"],
        }
        print(json.dumps(receipt), flush=True)
        return key, array, receipt

    with ThreadPoolExecutor(max_workers=4) as pool:
        retrieved = list(pool.map(read_tensor, keys))
    filename = "decoder.safetensors" if decoder else "towers.safetensors"
    save_file({key: array for key, array, _ in retrieved}, output / filename)
    (output / "checkpoint-receipt.json").write_text(
        json.dumps(
            {
                "hf_id": REPO,
                "revision": PIN,
                "scope": "layer 0 attention and layer 2 routing" if decoder else "audio and visual tensor ranges",
                "tensors": [receipt for _, _, receipt in retrieved],
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoder", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fetch(args.checkpoint, args.output, decoder=args.decoder)


if __name__ == "__main__":
    main()
