# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the recorded observation and its independent FP32 reference.

Stage the immutable pi0_old snapshot with the public PaliGemma tokenizer.model.
DATASET contains the files of the pinned Koch episode listed in
tests/data/koch/observation.json. Use LeRobot commit
7e241bd630a3719a56157a497ce5d08f244784f1, PyTorch 2.7.1 CPU, and
Transformers 5.5.4 in a separate environment. Decode the source clips with
PyAV 19.0.2 using --inputs-only, then use --reference-only with PyAV 15.1.0
in the LeRobot environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np


DATASET_REVISION = "384c413b9c738408b5890ae1adeddca1cc1aed3e"
CAMERAS = {
    "observation.images.camera0": "observation.images.laptop",
    "observation.images.camera1": "observation.images.phone",
}


def prepare_inputs(dataset: Path, target: Path):
    import av
    import pyarrow.parquet as pq
    from PIL import Image

    episode = "episode_000000"
    state_file = f"data/chunk-000/{episode}.parquet"
    columns = ["observation.state", "task_index", "frame_index"]
    row = pq.read_table(dataset / state_file, columns=columns).slice(0, 1).to_pylist()[0]
    assert row["frame_index"] == 0
    tasks = [json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text().splitlines()]
    task = next(item["task"] for item in tasks if item["task_index"] == row["task_index"])
    target.mkdir(parents=True, exist_ok=True)
    cameras = {}
    for name, source in CAMERAS.items():
        clip = f"videos/chunk-000/{source}/{episode}.mp4"
        image = name.rsplit(".", 1)[1] + ".png"
        with av.open(str(dataset / clip)) as container:
            frame = next(container.decode(video=0))
            pixels = frame.to_ndarray(format="rgb24")
        assert pixels.shape == (480, 640, 3)
        Image.fromarray(pixels).save(target / image, optimize=True)
        cameras[name] = {"file": image, "source": clip}
    observation = {
        "dataset": "danaaubakirova/koch_test",
        "revision": DATASET_REVISION,
        "episode": 0,
        "frame": 0,
        "state": row["observation.state"],
        "task": task,
        "cameras": cameras,
    }
    (target / "observation.json").write_text(json.dumps(observation, indent=2) + "\n")


def prepare_reference(checkpoint: Path, target: Path):
    import sentencepiece
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.pi0.configuration_pi0 import PI0Config
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from PIL import Image
    from safetensors.torch import load_file
    from torch.nn import functional as F

    observation = json.loads((target / "observation.json").read_text())
    features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        **{name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
           for name in observation["cameras"]},
    }
    config = PI0Config(
        dtype="float32", device="cpu", input_features=features,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    )
    policy = PI0Policy(config).eval()
    weights = load_file(checkpoint / "model.safetensors")
    policy.load_state_dict(policy._fix_pytorch_state_dict_keys(weights, config), strict=True)
    del weights
    torch.set_float32_matmul_precision("highest")

    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    task = observation["task"]
    prompt = task if task.endswith("\n") else task + "\n"
    ids = tokenizer.encode(prompt, add_bos=True)[:48]
    tokens = torch.tensor([ids + [0] * (48 - len(ids))])
    token_mask = torch.arange(48)[None] < len(ids)
    images = []
    for camera in observation["cameras"].values():
        with Image.open(target / camera["file"]) as image:
            pixels = np.array(image.convert("RGB"), copy=True)
        pixels = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 255
        # The legacy checkpoint specifies bilinear interpolation and zero padding on the top/left.
        height, width = pixels.shape[-2:]
        ratio = max(height, width) / 224
        resized_shape = int(height / ratio), int(width / ratio)
        resized = F.interpolate(pixels, size=resized_shape, mode="bilinear", align_corners=False)
        pad = (224 - resized_shape[1], 0, 224 - resized_shape[0], 0)
        images.append(F.pad(resized, pad) * 2 - 1)
    state = F.pad(torch.tensor([observation["state"]], dtype=torch.float32), (0, 26))
    noise_file = Path(__file__).resolve().parent / "data/koch/noise.f32"
    noise = torch.from_numpy(np.fromfile(noise_file, dtype="<f4").reshape(1, 50, 32))
    masks = [torch.ones(1, dtype=torch.bool) for _ in images]
    with torch.inference_mode():
        actions = policy.model.sample_actions(images, masks, tokens, token_mask, state, noise=noise)[0, :, :6]
    assert actions.shape == (50, 6) and torch.isfinite(actions).all()
    noise.numpy().astype("<f4").tofile(target / "noise.f32")
    actions.numpy().astype("<f4").tofile(target / "reference.f32")
    (target / "prompt_tokens.json").write_text(json.dumps({
        "token_ids": tokens.tolist()[0],
        "token_mask": token_mask.int().tolist()[0],
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if args.inputs_only and args.reference_only:
        parser.error("choose at most one of --inputs-only and --reference-only")
    if not args.reference_only:
        prepare_inputs(args.dataset, args.target)
    if not args.inputs_only:
        prepare_reference(args.checkpoint, args.target)


if __name__ == "__main__":
    main()
