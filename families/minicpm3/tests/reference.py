# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the checkpoint's revision-pinned published Python reference."""

import os
from pathlib import Path
import stat

# File sizes bound staging and parsing for the manifest-pinned release.
_REFERENCE_FILES = {
    "added_tokens.json": 216,
    "config.json": 1929,
    "configuration_minicpm.py": 9229,
    "generation_config.json": 122,
    "modeling_minicpm.py": 71800,
    "pytorch_model.bin": 8148010378,
    "special_tokens_map.json": 1632,
    "tokenizer.json": 3676758,
    "tokenizer.model": 1181204,
    "tokenizer_config.json": 10413,
}


def _open_checkpoint_file(path: Path, size: int):
    stream = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb")
    metadata = os.fstat(stream.fileno())
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
        stream.close()
        raise ValueError(f"Invalid MiniCPM3 reference file size or type for {path.name}")
    return stream


def stage_reference_checkpoint(snapshot: Path, model_dir: Path, destination: Path) -> Path:
    """Stage from the trusted local Hub cache and compare any override byte for byte."""
    destination.mkdir(mode=0o700)
    compare_override = snapshot != model_dir
    for name, size in _REFERENCE_FILES.items():
        with (
            _open_checkpoint_file(snapshot / name, size) as trusted,
            _open_checkpoint_file(model_dir / name, size) as selected,
            (destination / name).open("xb") as output,
        ):
            remaining = size
            while remaining:
                length = min(remaining, 1024 * 1024)
                block = trusted.read(length)
                if len(block) != length:
                    raise ValueError(f"MiniCPM3 Hub file shortened during staging: {name}")
                if compare_override and selected.read(length) != block:
                    raise ValueError(f"MiniCPM3 override differs from the pinned snapshot: {name}")
                output.write(block)
                remaining -= length
            if trusted.read(1) or (compare_override and selected.read(1)):
                raise ValueError(f"MiniCPM3 reference file grew during staging: {name}")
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
