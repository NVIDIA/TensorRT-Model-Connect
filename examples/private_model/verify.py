# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native CLI with the PyTorch model for the same checkpoint."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from tiny import embed, make_model


def verify(lab):
    model = make_model()
    model.load_state_dict(load_file(lab / "checkpoint/model.safetensors"))
    root = lab / "deploy"
    for text in ("a", "b", "c", "abca", "xyz", "A-b!cc"):
        command = [
            root / "trtmc",
            "embed",
            root / "abc.bundle",
            "--runtime-root",
            root,
            "--text",
            text,
        ]
        result = json.loads(subprocess.check_output(command, text=True))
        expected = embed(model, text)
        if result["dim"] != len(expected):
            raise ValueError(f"Unexpected embedding dimension for {text!r}")
        torch.testing.assert_close(result["values"], expected, rtol=0, atol=0)
        print(f"PASS {text!r} -> {expected}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
