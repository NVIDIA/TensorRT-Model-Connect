# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A deterministic PyTorch checkpoint and an independent CPU reference."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def make_model():
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0, -1.0], [-1.0, 0.0, 3.0]]))
        model.bias.copy_(torch.tensor([0.5, -0.5]))
    return model.eval()


def embed(model, text):
    counts = torch.tensor([[text.count(c) for c in "abc"]], dtype=torch.float32)
    return model(counts)[0].tolist()


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    model = make_model()
    (directory / "config.json").write_text(json.dumps({"model_type": "private_abc"}))
    save_file(model.state_dict(), directory / "model.safetensors")
    print("abca", embed(model, "abca"))
