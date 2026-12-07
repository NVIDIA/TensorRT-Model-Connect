# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the checkpoint's revision-pinned published Python reference."""

import hashlib
from pathlib import Path
import shutil

# Contents of openbmb/MiniCPM3-4B at d6b14ddaefdb11c624dd75c3c779549bc90b08cb.
_REFERENCE_SHA256 = {
    "added_tokens.json": "4760fcbf90bc193f33827ffe02f2e7ba1af1ec43644cc02ac22fdd611f6cca15",
    "config.json": "cf1d08cb7c1815c676e685bd6ce94eb8b85a57d53871e6e159ee8c650717d98a",
    "configuration_minicpm.py": "60c9d2cba0d4aebcd64e573cb072e80caf6b067f9bdfcb06079990c0d61a3bba",
    "generation_config.json": "4ae895d10225b5323fbce89f59fcbb2866f74c9a1008f4b1d3c8d6f6a1749591",
    "modeling_minicpm.py": "a964ac7a8a2fc5a6192b9abbf4b78c548dd1c6097c83f60d57705b5f8da44846",
    "special_tokens_map.json": "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76",
    "tokenizer.json": "b00802b71a613e3f7df3899fe9643a3ff949736d333a2b892448a974383fe372",
    "tokenizer.model": "bb74d51116831c3bf65db812c553f94ab0c88dcf97a5bbb37e3504f6d359c530",
    "tokenizer_config.json": "25620d5a3f5727bba2fb403624f2c9a7bba55a7d00205829650cd1e3c646aae0",
    "pytorch_model.bin": "f4c69dfe493d3b644071e1b3820d68f49bcd6674cd40e71b9e451b8534586613",
}


def stage_reference_checkpoint(model_dir: Path, destination: Path) -> Path:
    """Create a private copy containing only the verified reference inputs."""
    destination.mkdir(mode=0o700)
    for name, expected in _REFERENCE_SHA256.items():
        target = destination / name
        shutil.copyfile(model_dir / name, target)
        with target.open("rb") as staged:
            actual = hashlib.file_digest(staged, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"MiniCPM3 reference checkpoint digest mismatch for {name}")
    return destination


def reference_config(model_dir):
    import transformers
    from transformers import AutoConfig

    if transformers.__version__ != "4.41.2":
        raise RuntimeError("MiniCPM3 reference requires tests/requirements.txt in an isolated environment")
    return AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)


def reference_model(model_dir):
    import torch
    from transformers import AutoModelForCausalLM

    reference_config(model_dir)
    return AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32,
        trust_remote_code=True, local_files_only=True, attn_implementation="eager").cuda().eval()
