# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the DLRMv3 dense model directory under ``<environment>/trtmc-reference/dlrmv3``:
download MLPerf Inference v6.0 ``non_sparse.ckpt`` and convert it with families.hstu.checkpoint."""

from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

FAMILY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FAMILY.parents[1]))


def main() -> None:
    from families.hstu.checkpoint import DEFAULT_URL, convert

    destination = Path(sys.prefix) / "trtmc-reference" / "dlrmv3"
    if (destination / "dlrmv3_weights.npz").is_file() and (destination / "config.json").is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dlrmv3.", dir=destination.parent) as tmp:
        raw = Path(tmp) / "non_sparse.ckpt"
        req = urllib.request.Request(DEFAULT_URL, headers={"User-Agent": "trtmc-hstu-prepare/1.0"})
        with urllib.request.urlopen(req, timeout=600) as response, open(raw, "wb") as handle:
            shutil.copyfileobj(response, handle)
        convert(raw, destination)


if __name__ == "__main__":
    main()
