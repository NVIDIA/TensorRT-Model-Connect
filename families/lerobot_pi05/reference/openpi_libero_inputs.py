# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI LIBERO conversion-parity inputs: recorded LIBERO observations with OpenPI camera names
and the 10-step flow-noise prefix."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random

from families.lerobot_pi05.tests.official_reference import fixed_noise

SOURCE = json.loads((Path(__file__).resolve().parents[1] / "tests/fixture-source.json").read_text(encoding="utf-8"))
CAMERAS = {"observation/image": "image.png", "observation/wrist_image": "wrist_image.png"}
HORIZON = 10
SEED = 20261113


def main() -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    spec = SOURCE["frames"]
    kwargs = {"repo_id": spec["dataset"], "repo_type": "dataset", "revision": spec["revision"]}
    info = json.loads(Path(hf_hub_download(filename="meta/info.json", **kwargs)).read_text(encoding="utf-8"))
    episodes = [
        json.loads(line)
        for line in Path(hf_hub_download(filename="meta/episodes.jsonl", **kwargs)).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    generator = random.Random(SEED)
    # Draw from a fixed 50-sample prefix (or arguments.count if larger) so --count 1 matches the first quality sample.
    pool_size = min(len(episodes), max(50, arguments.count))
    chosen = generator.sample(episodes, pool_size)
    frames = [generator.randrange(int(episode["length"])) for episode in chosen]
    noise = [float(value) for value in fixed_noise()[:HORIZON].reshape(-1)]
    records = []
    cache_root = arguments.output / f"openpi-libero-{spec['revision'][:12]}"
    for episode, frame in list(zip(chosen, frames))[: arguments.count]:
        index = int(episode["episode_index"])
        directory = cache_root / f"ep{index:04d}_f{frame:03d}"
        expected_source = f"{spec['dataset']}@{spec['revision']} episode {index} frame {frame}"
        obs_file = directory / "observation.json"
        cached = (
            obs_file.is_file()
            and json.loads(obs_file.read_text(encoding="utf-8")).get("source") == expected_source
        )
        if not cached:
            path = info["data_path"].format(episode_chunk=index // int(info["chunks_size"]), episode_index=index)
            row = pq.read_table(hf_hub_download(filename=path, **kwargs)).slice(frame, 1).to_pylist()[0]
            directory.mkdir(parents=True, exist_ok=True)
            for column, name in (("image", "image.png"), ("wrist_image", "wrist_image.png")):
                Image.open(io.BytesIO(row[column]["bytes"])).convert("RGB").save(directory / name)
            obs_file.write_text(json.dumps({
                "source": expected_source,
                "state": [float(value) for value in row["state"]],
                "task": episode["tasks"][0],
            }), encoding="utf-8")
        observation = json.loads(obs_file.read_text(encoding="utf-8"))
        records.append({
            "id": f"openpi-libero/episode{index}/frame{frame}",
            "cluster": f"episode{index}",
            "request": {
                "images": [{"name": name, "image_path": str(directory / file)} for name, file in CAMERAS.items()],
                "state": observation["state"],
                "prompt": observation["task"],
                "noise": noise,
            },
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
