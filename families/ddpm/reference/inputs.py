# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent CIFAR-10 sampling cases from the DDPM family manifest."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def records(count: int) -> list[dict]:
    manifest = Path(__file__).resolve().parents[1] / "tests/manifests/ddpm-cifar10.json"
    case = json.loads(manifest.read_text())["testcases"][0]
    noise = np.random.default_rng(2026).standard_normal((1, 3, 32, 32), dtype=np.float32)
    latent = {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}
    return [{"id": str(seed), "request": {"prompt": "", "num_steps": case["num_steps"],
                                          "seed": seed, "initial_latents_path": latent}}
            for seed in case["seeds"][:count]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
