# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent cases from the Anima family manifest."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def records(count: int) -> list[dict]:
    manifest = Path(__file__).resolve().parents[1] / "tests/manifests/anima-base-v1.0.json"
    case = json.loads(manifest.read_text())["testcases"][0]
    result = []
    inputs = [
        {"prompt": case["test_prompt"], "negative_prompt": case["negative_prompt"],
         "num_steps": case["num_steps"], "seed": case["seed"]},
        *case["additional_inputs"],
    ]
    for index, item in enumerate(inputs[:max(0, count)]):
        seed = item["seed"]
        noise = np.random.default_rng(seed).standard_normal((1, 16, 1, 8, 8), dtype=np.float32)
        result.append({"id": str(index), "request": {
            "prompt": item["prompt"], "negative_prompt": item["negative_prompt"],
            "num_steps": item["num_steps"], "seed": seed,
            "initial_latents_path": {"$file": {
                "suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode(),
            }},
        }})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
