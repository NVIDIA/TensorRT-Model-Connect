# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenPI DROID conversion-parity inputs: recorded frames from the pinned aractingi/droid_100_test
dataset decoded deterministically with libdav1d and paired with the 15-step flow noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

DATASET = "aractingi/droid_100_test"
REVISION = "ae1ae6519703520d5e78b11cadb00cc028499d7f"
CAMERAS = (
    ("observation/exterior_image_1_left", "observation.image.exterior_image_1_left", "exterior.png"),
    ("observation/wrist_image_left", "observation.image.wrist_image_left", "wrist.png"),
)
HORIZON = 15
NOISE_SEED = 20261006
SELECTION_SEED = 20261209


def _recorded_rgb(frame) -> np.ndarray:
    """Reconstruct RGB bytes from limited-range BT.601 YUV420P deterministically across CPUs."""
    if frame.format.name != "yuv420p" or frame.color_range != 1 or frame.colorspace not in (2, 5, 6):
        raise ValueError("Expected an 8-bit limited-range BT.601 recorded observation")
    y, u, v = (
        np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)[:, : plane.width].astype(np.int32)
        for plane in frame.planes
    )

    def chroma(plane):
        return (plane - 128).repeat(2, axis=0).repeat(2, axis=1)[: y.shape[0], : y.shape[1]]

    u, v = chroma(u), chroma(v)
    luma = (y - 16) * 9539 // 8192
    red = luma + v * 13075 // 8192
    green = luma + u * -3209 // 8192 + v * -6660 // 8192
    blue = luma + u * 16525 // 8192
    return np.stack((red, green, blue), axis=-1).clip(0, 255).astype(np.uint8)


def _decode_frames(video_path: Path, target_indices: set[int]) -> dict[int, np.ndarray]:
    import av

    needed = max(target_indices)
    decoded: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if stream.codec_context.name == "av1":
            codec = av.CodecContext.create("libdav1d", "r")
            codec.extradata = stream.codec_context.extradata
            frames = (frame for packet in container.demux(stream) for frame in codec.decode(packet))
        else:
            frames = container.decode(stream)
        for idx, frame in enumerate(frames):
            if idx in target_indices:
                decoded[idx] = _recorded_rgb(frame)
            if idx >= needed:
                break
    return decoded


def _read_cached(obs_file: Path, expected_source: str, required_images: tuple[str, ...]) -> dict | None:
    if not obs_file.is_file() or not all((obs_file.parent / name).is_file() for name in required_images):
        return None
    try:
        parsed = json.loads(obs_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) and parsed.get("source") == expected_source else None


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    kwargs = {"repo_id": DATASET, "repo_type": "dataset", "revision": REVISION}
    info = json.loads(Path(hf_hub_download(filename="meta/info.json", **kwargs)).read_text(encoding="utf-8"))
    episodes = [
        ep
        for line in Path(hf_hub_download(filename="meta/episodes.jsonl", **kwargs)).read_text(encoding="utf-8").splitlines()
        if line.strip()
        for ep in (json.loads(line),)
        if ep.get("tasks") and str(ep["tasks"][0]).strip()
    ]
    generator = random.Random(SELECTION_SEED)
    # Pick frames round-robin across all episodes (episode 0 frame 0 first, matching the E2E case).
    plan: list[tuple[dict, int]] = []
    per_ep = max(1, (arguments.count + len(episodes) - 1) // len(episodes))
    by_ep_frames: dict[int, list[int]] = {}
    for episode in episodes:
        index, length = int(episode["episode_index"]), int(episode["length"])
        picks = [0]
        if per_ep > 1 and length > 1:
            picks += sorted(generator.sample(range(1, length), min(per_ep - 1, length - 1)))
        by_ep_frames[index] = picks
    for depth in range(per_ep):
        for episode in episodes:
            picks = by_ep_frames[int(episode["episode_index"])]
            if depth < len(picks) and len(plan) < arguments.count:
                plan.append((episode, picks[depth]))

    cache_root = arguments.output / f"openpi-droid-{REVISION[:12]}"
    image_files = tuple(filename for _, _, filename in CAMERAS)
    needed_by_ep: dict[int, set[int]] = {}
    for episode, frame_idx in plan:
        index = int(episode["episode_index"])
        directory = cache_root / f"ep{index:04d}_f{frame_idx:03d}"
        obs_file = directory / "observation.json"
        expected_source = f"{DATASET}@{REVISION} episode {index} frame {frame_idx}"
        if _read_cached(obs_file, expected_source, image_files) is None:
            needed_by_ep.setdefault(index, set()).add(frame_idx)

    for episode in episodes:
        index = int(episode["episode_index"])
        if index not in needed_by_ep:
            continue
        frame_set = needed_by_ep[index]
        chunk = index // int(info["chunks_size"])
        parquet_path = hf_hub_download(
            filename=info["data_path"].format(episode_chunk=chunk, episode_index=index), **kwargs,
        )
        table = pq.read_table(parquet_path)
        decoded_cams = {}
        for _, video_key, filename in CAMERAS:
            mp4 = Path(hf_hub_download(
                filename=info["video_path"].format(episode_chunk=chunk, video_key=video_key, episode_index=index),
                **kwargs,
            ))
            decoded_cams[filename] = _decode_frames(mp4, frame_set)
        for frame_idx in sorted(frame_set):
            row = table.slice(frame_idx, 1).to_pylist()[0]
            joint = [float(v) for v in row["observation.state.joint_position"]]
            raw_grip = row["observation.state.gripper_position"]
            grip = [float(v) for v in raw_grip] if isinstance(raw_grip, (list, tuple)) else [float(raw_grip)]
            directory = cache_root / f"ep{index:04d}_f{frame_idx:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            for _, _, filename in CAMERAS:
                Image.fromarray(decoded_cams[filename][frame_idx]).save(directory / filename)
            _write_json_atomic(directory / "observation.json", {
                "source": f"{DATASET}@{REVISION} episode {index} frame {frame_idx}",
                "state": joint + grip,
                "task": episode["tasks"][0],
            })

    noise = [
        float(value)
        for value in np.random.default_rng(NOISE_SEED).standard_normal((HORIZON, 32), dtype=np.float32).reshape(-1)
    ]
    records = []
    for episode, frame_idx in plan:
        index = int(episode["episode_index"])
        directory = cache_root / f"ep{index:04d}_f{frame_idx:03d}"
        observation = json.loads((directory / "observation.json").read_text(encoding="utf-8"))
        records.append({
            "id": f"openpi-droid/episode{index}/frame{frame_idx}",
            "cluster": f"episode{index}",
            "request": {
                "images": [{"name": cam, "image_path": str(directory / filename)} for cam, _, filename in CAMERAS],
                "state": observation["state"],
                "prompt": observation["task"],
                "noise": noise,
            },
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
