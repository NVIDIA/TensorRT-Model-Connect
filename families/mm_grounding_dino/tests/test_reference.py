# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from families.mm_grounding_dino.reference.checkpoint import restore_decoder_heads


def test_reference_uses_independent_checkpoint_heads(tmp_path):
    bbox = torch.nn.Linear(1, 1, bias=False)
    classifier = torch.nn.Module()
    classifier.bias = torch.nn.Parameter(torch.zeros(()))
    reference = SimpleNamespace(
        bbox_embed=torch.nn.ModuleList([bbox, bbox]),
        class_embed=torch.nn.ModuleList([classifier, classifier]),
        model=SimpleNamespace(decoder=SimpleNamespace()),
    )
    save_file({
        "bbox_embed.0.weight": torch.full((1, 1), 2.0),
        "model.decoder.bbox_embed.1.weight": torch.full((1, 1), 3.0),
        "class_embed.0.bias": torch.tensor(4.0),
        "model.decoder.class_embed.1.bias": torch.tensor(5.0),
    }, str(tmp_path / "model.safetensors"))

    restore_decoder_heads(reference, tmp_path)

    assert [head.weight.item() for head in reference.bbox_embed] == [2.0, 3.0]
    assert [head.bias.item() for head in reference.class_embed] == [4.0, 5.0]
    assert reference.model.decoder.bbox_embed is reference.bbox_embed
    assert reference.model.decoder.class_embed is reference.class_embed
