# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from families.chronos_bolt.tests import ranked_forecast


def test_rank_streams_require_one_complete_equal_forecast_per_rank(tmp_path):
    values = [float(i) for i in range(1000)]
    for rank in (3, 0, 2, 1):
        path = tmp_path / f"rank-{rank}.json"
        path.write_text(json.dumps({"values": values}) + "\n")
    streams = ranked_forecast.rank_streams(tmp_path, 4)
    assert len(streams[0]) > 4096
    assert ranked_forecast.parse_forecasts(streams) == [{"values": values}] * 4
    with pytest.raises(AssertionError, match="differ across ranks"):
        ranked_forecast.parse_forecasts([*streams[:3], json.dumps({"values": values[:-1]})])
    with pytest.raises(AssertionError, match="rank 1 returned 0"):
        ranked_forecast.parse_forecasts([streams[0], "", *streams[2:]])
    with pytest.raises(AssertionError, match="rank 2 returned 2"):
        ranked_forecast.parse_forecasts([*streams[:2], streams[2] * 2, streams[3]])
    with pytest.raises(json.JSONDecodeError):
        ranked_forecast.parse_forecasts([streams[0][:-4], *streams[1:]])
    (tmp_path / "rank-2.json").unlink()
    with pytest.raises(AssertionError, match="stdout for all 4 ranks"):
        ranked_forecast.rank_streams(tmp_path, 4)


def test_mpi_child_owns_its_global_rank_stream_and_honors_visible_device_order(tmp_path):
    env = {**os.environ, "OMPI_COMM_WORLD_RANK": "3", "OMPI_COMM_WORLD_LOCAL_RANK": "2",
           "CUDA_VISIBLE_DEVICES": "3,1,0,2"}
    command = [sys.executable, str(Path(ranked_forecast.__file__)), str(tmp_path), "4", sys.executable,
               "-c", "import os,sys; print(os.environ['CUDA_VISIBLE_DEVICES']); print('diagnostic',file=sys.stderr)"]
    first = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    output = tmp_path / "rank-3.json"
    assert first.stdout == "" and first.stderr.strip() == "diagnostic" and output.read_text() == "0\n"
    duplicate = subprocess.run(command, env=env, capture_output=True, text=True)
    assert duplicate.returncode != 0 and output.read_text() == "0\n"
    outside = subprocess.run(command, env={**env, "OMPI_COMM_WORLD_RANK": "4"}, capture_output=True)
    assert outside.returncode != 0 and not (tmp_path / "rank-4.json").exists()
