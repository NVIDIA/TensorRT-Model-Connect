# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ESMFold2 conversion-parity inputs: seeded single-chain proteins of 24 to 126 residues (fitting the
128-token ESMC context after [BOS]/[EOS]) from the pinned UniRef50 test shard (zgcarvalho/uniref50-test,
CC-BY-4.0), written as single-record FASTA files. Run as ``python inputs.py --count N --output DIR``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

DATASET = (
    "zgcarvalho/uniref50-test",
    "0e0e4f88b99cf30f5ec2432c1c38c9908a08e5e8",
    "data/test-00000-of-00008-c0f2d5a0ed5fe5d1.parquet",
)
SEED = 20261203
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def main() -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    repo, revision, filename = DATASET
    table = pq.read_table(
        hf_hub_download(repo, filename, repo_type="dataset", revision=revision),
        columns=["sequence"],
    )
    sequences = sorted(
        {
            sequence
            for sequence in table.column("sequence").to_pylist()
            if 24 <= len(sequence) <= 126 and set(sequence) <= AMINO_ACIDS
        }
    )
    random.Random(SEED).shuffle(sequences)
    records = []
    for index, sequence in enumerate(sequences[: arguments.count]):
        fasta = arguments.output / f"protein-{index:05d}.txt"
        fasta.write_text(f">uniref50-test/{index}\n{sequence}\n", encoding="utf-8")
        records.append(
            {
                "id": f"uniref50-test/{index}",
                "cluster": f"uniref50-test/{index}",
                "request": {"document_path": str(fasta), "seed": 0, "diffusion_samples": 1},
                "residues": len(sequence),
            }
        )
    if len(records) < arguments.count:
        raise RuntimeError(f"only {len(records)} of {arguments.count} sequences fit the ESMFold2 profile")
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
