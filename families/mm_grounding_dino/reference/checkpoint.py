# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the independent decoder heads of the MM Grounding DINO Large All reference."""

from copy import deepcopy
from pathlib import Path

import torch
from safetensors import safe_open


def restore_decoder_heads(reference, checkpoint: Path) -> None:
    """Preserve the checkpoint's untied heads with the pinned Transformers loader.

    Transformers 5.2 ties decoder layers together when loading this checkpoint
    even though its configuration disables sharing. The file stores the first
    head at the top level and the other heads under the decoder.
    """
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        for name in ("bbox_embed", "class_embed"):
            modules = torch.nn.ModuleList()
            for index, original in enumerate(getattr(reference, name)):
                module = deepcopy(original)
                prefix = f"model.decoder.{name}.{index}" if index else f"{name}.0"
                module.load_state_dict({
                    param: weights.get_tensor(f"{prefix}.{param}") for param in module.state_dict()
                })
                modules.append(module)
            setattr(reference, name, modules)
            setattr(reference.model.decoder, name, modules)
