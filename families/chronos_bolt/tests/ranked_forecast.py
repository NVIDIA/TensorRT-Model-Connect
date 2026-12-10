# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a native forecaster and return one complete JSON response from each MPI rank."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def rank_streams(directory: Path, count: int) -> list[str]:
    files = sorted(directory.glob("*/rank.*/stdout"), key=lambda path: int(path.parent.name[5:]))
    ranks = [int(path.parent.name[5:]) for path in files]
    assert ranks == list(range(count)), f"expected stdout for all {count} ranks, found {ranks}"
    return [path.read_text(encoding="utf-8") for path in files]


def parse_forecasts(streams: list[str]) -> list[dict]:
    results = []
    for rank, stream in enumerate(streams):
        forecasts = [json.loads(line) for line in stream.splitlines() if line.lstrip().startswith("{")]
        assert len(forecasts) == 1, f"rank {rank} returned {len(forecasts)} forecast records"
        results.append(forecasts[0])
    assert results and all(row == results[0] for row in results), "forecasts differ across ranks"
    return results


def run_forecasts(command: list[str], runtime: Path, ranks: int, timeout: int) -> list[dict]:
    from tools.e2e_evidence import record_evidence

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(runtime), env.get("LD_LIBRARY_PATH"))))
    with TemporaryDirectory(prefix="chronos-bolt-ranks-") as temp:
        streams_path = Path(temp) / "streams"
        if ranks > 1:
            launcher = shutil.which("mpirun")
            assert launcher, "Chronos-Bolt multi-GPU qualification requires mpirun"
            exports = ["-x", "LD_LIBRARY_PATH"]
            if "CUDA_VISIBLE_DEVICES" in env:
                exports += ["-x", "CUDA_VISIBLE_DEVICES"]
            # MPI may interleave large JSON writes on its merged pipe. Each rank writes its own stream.
            command = [launcher, "--output-filename", str(streams_path), *exports,
                       "-np", str(ranks), sys.executable, str(Path(__file__).resolve()), *command]
        completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
        record_evidence("commands", {"argv": command})
        record_evidence("native", {"stderr": completed.stderr})
        assert completed.returncode == 0, f"{command[0]} exited {completed.returncode}: {completed.stderr[-2000:]}"
        streams = rank_streams(streams_path, ranks) if ranks > 1 else [completed.stdout]
        return parse_forecasts(streams)


if __name__ == "__main__":
    # Each rank opens its own engine section on a separate visible local device.
    local_rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = str(local_rank) if visible is None else visible.split(",")[local_rank].strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.execvp(sys.argv[1], sys.argv[1:])
